#include "CanSendEncoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

#include <glog/logging.h>
#include "class_loader.hpp"
#include "control_plane.hpp"
#include "json.hpp"

namespace
{
void write_i16_le(std::uint8_t *bytes, std::int16_t value)
{
    const std::uint16_t raw = static_cast<std::uint16_t>(value);
    bytes[0] = static_cast<std::uint8_t>(raw & 0xFFU);
    bytes[1] = static_cast<std::uint8_t>((raw >> 8U) & 0xFFU);
}

std::int16_t degrees_to_centidegrees(double value, double minimum, double maximum)
{
    const double bounded = std::clamp(value, minimum, maximum);
    const long rounded = std::lround(bounded * 100.0);
    return static_cast<std::int16_t>(std::clamp(rounded, -32768L, 32767L));
}

double wrap_180_deg(double deg)
{
    double r = std::fmod(deg + 180.0, 360.0);
    if (r < 0.0) r += 360.0;
    return r - 180.0;
}
} // namespace

namespace app_plugin
{
void CanSendEncoder::load_config()
{
    J_SEND_ENCODER.updateJson();
    if (!J_SEND_ENCODER.config_.isOpened()) throw std::runtime_error("failed to open config/can.json");
    const cv::FileNode can = J_SEND_ENCODER.config_["can"];
    const cv::FileNode send = J_SEND_ENCODER.config_["send"];
    if (can.empty() || send.empty()) throw std::runtime_error("can.json needs can and send objects");
    if (!can["interface"].empty()) can["interface"] >> m_interface;
    if (!send["period_ms"].empty())
        m_period = std::chrono::milliseconds(std::max(1, static_cast<int>(send["period_ms"])));
    if (!send["result_timeout_ms"].empty())
        m_result_timeout = std::chrono::milliseconds(std::max(1, static_cast<int>(send["result_timeout_ms"])));
    if (!can["reconnect_delay_ms"].empty())
        m_reconnect_delay = std::chrono::milliseconds(std::max(1, static_cast<int>(can["reconnect_delay_ms"])));
    if (!send["yaw_offset_deg"].empty()) send["yaw_offset_deg"] >> m_yaw_offset_deg;
    if (!send["pitch_offset_deg"].empty()) send["pitch_offset_deg"] >> m_pitch_offset_deg;
    if (!send["yaw_scale"].empty()) send["yaw_scale"] >> m_yaw_scale;
    if (!send["pitch_scale"].empty()) send["pitch_scale"] >> m_pitch_scale;
    if (!send["yaw_min_deg"].empty()) send["yaw_min_deg"] >> m_yaw_min_deg;
    if (!send["yaw_max_deg"].empty()) send["yaw_max_deg"] >> m_yaw_max_deg;
    if (!send["pitch_min_deg"].empty()) send["pitch_min_deg"] >> m_pitch_min_deg;
    if (!send["pitch_max_deg"].empty()) send["pitch_max_deg"] >> m_pitch_max_deg;
    if (!send["shoot_buff_mode"].empty()) m_buff_mode = static_cast<int>(send["shoot_buff_mode"]);
    if (!send["shoot_mode_when_fire"].empty()) m_fire_mode = static_cast<int>(send["shoot_mode_when_fire"]);
    if (m_interface.empty()) throw std::runtime_error("can.interface cannot be empty");
    if (m_period >= std::chrono::milliseconds(50))
        throw std::runtime_error("send.period_ms must remain below the MCU 50 ms freshness limit");
    if (m_buff_mode > 3 || (m_fire_mode != 2 && m_fire_mode != 3))
        throw std::runtime_error("invalid shoot_buff_mode or shoot_mode_when_fire");
    if (m_yaw_min_deg > m_yaw_max_deg || m_pitch_min_deg > m_pitch_max_deg)
        throw std::runtime_error("invalid send angle limits");

    // 加载 100 Hz 双轴 MPC 配置，并使限位不超出 can.json 的安全边界
    gimbal_mpc::GimbalMpcConfig mpc_cfg =
        gimbal_mpc::GimbalMpcConfig::load_from_json((SEND_ENCODER_CONFIG_DIR / "gimbal_mpc.json").string());
    mpc_cfg.yaw.min_deg = std::max(mpc_cfg.yaw.min_deg, m_yaw_min_deg);
    mpc_cfg.yaw.max_deg = std::min(mpc_cfg.yaw.max_deg, m_yaw_max_deg);
    mpc_cfg.pitch.min_deg = std::max(mpc_cfg.pitch.min_deg, m_pitch_min_deg);
    mpc_cfg.pitch.max_deg = std::min(mpc_cfg.pitch.max_deg, m_pitch_max_deg);
    m_mpc.configure(mpc_cfg);
    LOG(INFO) << "[SendEncoder] GimbalMPC loaded: enabled=" << mpc_cfg.enabled
              << " dt=" << mpc_cfg.dt_s << "s yaw=" << mpc_cfg.yaw.enabled
              << " pitch=" << mpc_cfg.pitch.enabled;

    m_next_send = std::chrono::steady_clock::now();
    m_config_loaded = true;
}

void CanSendEncoder::initialize_endpoint(const app::Context &context)
{
    if (!m_input) m_input.emplace(context.get_buffer_subscriber<FireResult>(this));
    if (!m_ecs_input) m_ecs_input.emplace(context.get_channel_subscriber<ECSData>(this, {}, true));
}

bool CanSendEncoder::connect_can()
{
    try
    {
        m_can.open(m_interface);
        LOG(INFO) << "[SendEncoder] sending 0x100 on " << m_interface
                  << " every " << m_period.count() << " ms";
        return true;
    }
    catch (const std::exception &error)
    {
        LOG_EVERY_N(ERROR, 10) << "[SendEncoder] SocketCAN open failed: " << error.what();
        return false;
    }
}

can_frame CanSendEncoder::build_frame(std::chrono::steady_clock::time_point now, double loop_dt_s)
{
    const bool fresh = !ControlPlane::instance().restart_pending() &&
                       m_latest && now - m_last_result <= m_result_timeout;
    // 云台介入关闭时仍消费并保留算法结果，但只发送“不接管、不瞄准、不开火”的安全帧。
    const bool found = ControlPlane::instance().gimbal_control_enabled() &&
                       fresh && m_latest->is_find_buff;
    const bool fire_requested = found && m_latest->is_enable_fire;

    if (fire_requested && !m_previous_fire_request) m_single_fire_pending = true;
    m_previous_fire_request = fire_requested;

    std::uint8_t shoot_mode = found ? 1U : 0U;
    if (m_fire_mode == 2U && fire_requested)
        shoot_mode = 2U;
    else if (m_fire_mode == 3U && m_single_fire_pending)
    {
        shoot_mode = 3U;
        m_single_fire_pending = false;
    }

    const std::uint8_t aim_state = found ? 3U : 2U;
    const std::uint8_t flags = static_cast<std::uint8_t>(
        (shoot_mode & 0x03U) | ((m_buff_mode & 0x03U) << 2U) | ((aim_state & 0x03U) << 4U));

    can_frame frame{};
    frame.can_id = 0x100U;
    frame.can_dlc = 8;
    frame.data[0] = 0x33U;
    frame.data[1] = flags;
    frame.data[2] = m_frame_count++;
    frame.data[3] = 0xEEU;
    if (found)
    {
        const double raw_pitch_ecs = m_pitch_scale * m_latest->pitch + m_pitch_offset_deg;
        const double raw_yaw_ecs = m_yaw_scale * m_latest->yaw + m_yaw_offset_deg;

        double cmd_yaw_ecs = raw_yaw_ecs;
        double cmd_pitch_ecs = raw_pitch_ecs;
        if (m_mpc.enabled() && m_latest_ecs)
        {
            const double age_s = std::clamp(
                std::chrono::duration<double>(now - m_last_result).count(),
                0.0,
                std::chrono::duration<double>(m_result_timeout).count());
            const double target_yaw_now = wrap_180_deg(raw_yaw_ecs + m_target_yaw_rate_deg_s * age_s);
            const double target_pitch_now = std::clamp(
                raw_pitch_ecs + m_target_pitch_rate_deg_s * age_s, m_pitch_min_deg, m_pitch_max_deg);

            const gimbal_mpc::GimbalMpcOutput mpc_out = m_mpc.update(
                true,
                m_latest->target_switch_seq,
                target_yaw_now,
                target_pitch_now,
                m_target_yaw_rate_deg_s,
                m_target_pitch_rate_deg_s,
                m_latest_ecs->yaw,
                m_latest_ecs->pitch,
                loop_dt_s);
            cmd_yaw_ecs = mpc_out.yaw.command_deg;
            cmd_pitch_ecs = mpc_out.pitch.command_deg;
        }

        m_last_pitch_centideg = degrees_to_centidegrees(cmd_pitch_ecs, m_pitch_min_deg, m_pitch_max_deg);
        m_last_yaw_centideg = degrees_to_centidegrees(cmd_yaw_ecs, m_yaw_min_deg, m_yaw_max_deg);
        m_has_last_angle = true;
    }
    else if (m_mpc.enabled() && m_latest_ecs)
    {
        // 未找到目标或关闭接管时通知 MPC 进入 Hold 状态
        m_mpc.update(
            false, 0, m_latest_ecs->yaw, m_latest_ecs->pitch, 0.0, 0.0,
            m_latest_ecs->yaw, m_latest_ecs->pitch, loop_dt_s);
    }
    if (m_has_last_angle)
    {
        // 上游未找到目标时下发 0 角，沿用上次有效角度，避免 CAN 角度在预测角与 0 之间跳变
        write_i16_le(frame.data + 4, m_last_pitch_centideg);
        write_i16_le(frame.data + 6, m_last_yaw_centideg);
    }
    return frame;
}

void CanSendEncoder::process(const app::Context &context)
{
    if (!m_config_loaded) load_config();
    initialize_endpoint(context);

    if (const auto ecs = m_ecs_input->try_get_new())
    {
        m_latest_ecs = *ecs;
    }

    if (const std::optional<FireResult> result = m_input->try_pop())
    {
        if (std::isfinite(result->yaw) && std::isfinite(result->pitch))
        {
            const auto rx_now = std::chrono::steady_clock::now();
            const double yaw_ecs = m_yaw_scale * result->yaw + m_yaw_offset_deg;
            const double pitch_ecs = m_pitch_scale * result->pitch + m_pitch_offset_deg;
            if (result->is_find_buff)
            {
                const double dt_s = m_has_prev_target
                    ? std::chrono::duration<double>(rx_now - m_last_result).count()
                    : 0.0;
                const bool switched =
                    !m_has_prev_target || result->target_switch_seq != m_prev_target_switch_seq;
                if (switched || dt_s < 0.004 || dt_s > 0.15)
                {
                    m_target_yaw_rate_deg_s = 0.0;
                    m_target_pitch_rate_deg_s = 0.0;
                }
                else
                {
                    constexpr double kRateAlpha = 0.45;
                    const double raw_yaw_rate = std::clamp(
                        wrap_180_deg(yaw_ecs - m_prev_target_yaw_ecs) / dt_s, -360.0, 360.0);
                    const double raw_pitch_rate = std::clamp(
                        (pitch_ecs - m_prev_target_pitch_ecs) / dt_s, -240.0, 240.0);
                    m_target_yaw_rate_deg_s =
                        kRateAlpha * raw_yaw_rate + (1.0 - kRateAlpha) * m_target_yaw_rate_deg_s;
                    m_target_pitch_rate_deg_s =
                        kRateAlpha * raw_pitch_rate + (1.0 - kRateAlpha) * m_target_pitch_rate_deg_s;
                }
                m_prev_target_yaw_ecs = yaw_ecs;
                m_prev_target_pitch_ecs = pitch_ecs;
                m_prev_target_switch_seq = result->target_switch_seq;
                m_has_prev_target = true;
            }
            else
            {
                m_has_prev_target = false;
                m_target_yaw_rate_deg_s = 0.0;
                m_target_pitch_rate_deg_s = 0.0;
            }
            m_latest = *result;
            m_last_result = rx_now;
        }
        else
        {
            LOG_EVERY_N(ERROR, 20) << "[SendEncoder] rejected non-finite pitch/yaw";
            m_latest.reset();
            m_has_prev_target = false;
        }
    }

    const auto now = std::chrono::steady_clock::now();
    if (now < m_next_send) std::this_thread::sleep_until(m_next_send);
    const auto send_time = std::chrono::steady_clock::now();
    const double loop_dt_s = m_has_last_send
        ? std::clamp(std::chrono::duration<double>(send_time - m_last_send).count(), 0.001, 0.05)
        : std::chrono::duration<double>(m_period).count();
    m_last_send = send_time;
    m_has_last_send = true;

    m_next_send += m_period;
    if (send_time > m_next_send + 4 * m_period) m_next_send = send_time + m_period;

    if (!m_can.is_open() && !connect_can())
    {
        std::this_thread::sleep_for(m_reconnect_delay);
        return;
    }
    const can_frame frame = build_frame(send_time, loop_dt_s);
    if (!m_can.send(frame))
    {
        LOG_EVERY_N(ERROR, 20) << "[SendEncoder] 0x100 transmit failed; reconnecting";
        m_can.close();
    }
}
} // namespace app_plugin

REGISTER_PLUGIN("SendEncoder", app_plugin::CanSendEncoder)
