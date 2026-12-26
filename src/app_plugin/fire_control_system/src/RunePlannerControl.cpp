#include "RunePlannerControl.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#include <glog/logging.h>

#include "class_loader.hpp"
#include "control_plane.hpp"
#include "img_viz.hpp"
#include "json.hpp"
#include "power_rune_interface.hpp"
#include "transform_tools/transform_tools.h"

namespace
{
double wrap_180(double degree)
{
    degree = std::fmod(degree + 180.0, 360.0);
    if (degree < 0.0) degree += 360.0;
    return degree - 180.0;
}
} // namespace

namespace app_plugin
{

void RunePlannerControl::initialize(const app::Context &context)
{
    if (!m_ecs_input)
        m_ecs_input.emplace(context.get_channel_subscriber<ECSData>(this, {}, true));
    if (!m_track_input)
        m_track_input.emplace(context.get_buffer_subscriber<TrackResult>(this));
    if (!m_output)
        m_output.emplace(context.get_buffer_publisher<FireResult>(this));

    J_FIRE_CONTROL.updateJson();
    if (!J_FIRE_CONTROL.config_.isOpened())
        throw std::runtime_error(
            "failed to open fire control config: " +
            (FIRE_CONTROL_CONFIG_DIR / "fire_control_system.json").string());
    m_visualize = static_cast<int>(
        J_FIRE_CONTROL.config_["visualize"]["enabled"]) != 0;

    bool csv_enabled = true;
    const cv::FileNode csv_log = J_FIRE_CONTROL.config_["csv_log"];
    if (!csv_log.empty())
    {
        const cv::FileNode enabled = csv_log["enabled"];
        if (!enabled.empty()) csv_enabled = static_cast<int>(enabled) != 0;
    }
    m_csv_enabled = csv_enabled;
    initialize_csv_log();
    m_initialized = true;
}

void RunePlannerControl::initialize_csv_log()
{
    if (!m_csv_enabled) return;

    const std::filesystem::path log_dir = FIRE_CONTROL_CONFIG_DIR.parent_path() / "logs";
    std::error_code dir_error;
    std::filesystem::create_directories(log_dir, dir_error);

    const std::time_t now = std::time(nullptr);
    std::tm local{};
    localtime_r(&now, &local);
    char stamp[32];
    std::strftime(stamp, sizeof(stamp), "%Y%m%d-%H%M%S", &local);

    const std::filesystem::path path = log_dir / (std::string("angles_") + stamp + ".csv");
    m_csv_log.open(path, std::ios::out | std::ios::trunc);
    if (!m_csv_log.is_open())
    {
        m_csv_enabled = false;
        LOG(ERROR) << "[PlannerControl] failed to open angle csv: " << path;
        return;
    }
    m_csv_log << "timestamp_ms,mode,found,fire,algorithm_request,permit,"
                 "current_yaw_deg_ecs,current_pitch_deg_ecs,"
                 "target_yaw_deg_ecs,target_pitch_deg_ecs,"
                 "ballistic_status,fire_block_reason,target_data_age_s,cooldown_remaining_s\n"
              << std::fixed << std::setprecision(3);
    LOG(INFO) << "[PlannerControl] angle csv -> " << path;
}

void RunePlannerControl::publish_status(const FireResult &result) const
{
    if (!m_visualize || !ImgViz::enabled() || !m_latest_ecs)
        return;

    // result.yaw 是车系的逆时针角，电控 yaw 顺时针为正，叠加前统一换成电控约定。
    const ECSData &ecs = *m_latest_ecs;
    const double target_yaw_ecs = -result.yaw;
    const char *mode_name = result.mode == AimMode::BigRune ? "BIG RUNE"
        : result.mode == AimMode::SmallRune ? "SMALL RUNE"
        : "NOT RUNE";
    std::ostringstream text;
    text << std::fixed << std::setprecision(2)
         << mode_name
         << "\ncur  yaw " << ecs.yaw << "   pitch " << ecs.pitch;
    if (result.is_find_buff)
    {
        text << "\ntgt  yaw " << target_yaw_ecs << "   pitch " << result.pitch
             << "\nerr  yaw " << wrap_180(target_yaw_ecs - ecs.yaw)
             << "   pitch " << (result.pitch - ecs.pitch);
    }
    else
    {
        text << "\ntgt  --\nerr  --";
    }
    text << "\nready " << (ecs.is_ready ? 1 : 0)
         << "  found " << (result.is_find_buff ? 1 : 0)
         << "  fire " << (result.is_enable_fire ? 1 : 0);
    ImgViz::set_stream_status(text.str());
}

void RunePlannerControl::process(const app::Context &context)
{
    using Clock = std::chrono::steady_clock;
    static auto win_start = Clock::now();
    static double sum_wecs = 0.0, sum_wtrk = 0.0, sum_data = 0.0, sum_csv = 0.0, sum_tot = 0.0;
    static double max_wecs = 0.0, max_wtrk = 0.0, max_data = 0.0, max_csv = 0.0, max_tot = 0.0;
    static int count = 0;

    if (!m_initialized)
        initialize(context);

    // 严格保持参考流程：先等待最新 ECS，再等待本轮 TrackResult。
    const auto t0 = Clock::now();
    m_latest_ecs = *m_ecs_input->wait_next();
    const auto t1 = Clock::now();
    const TrackResult track = m_track_input->wait_pop();
    const auto t2 = Clock::now();

    FireResult result;
    result.mode = m_latest_ecs->mode;
    result.is_keep_shooting = false;

    std::uint8_t csv_ballistic_status = static_cast<std::uint8_t>(
        power_rune::BallisticSolveStatus::NotRun);
    std::uint8_t csv_block_reason = static_cast<std::uint8_t>(
        power_rune::FireBlockReason::NotRuneMode);
    double csv_algorithm_request = 0.0;
    double csv_data_age = 0.0;
    double csv_cooldown = 0.0;

    if (result.mode == AimMode::SmallRune || result.mode == AimMode::BigRune)
    {
        const bool is_big_rune = result.mode == AimMode::BigRune;
        const power_rune::RuneSendData rune_data = power_rune::get_rune_data(is_big_rune);

        csv_algorithm_request = rune_data.is_enable_fire;
        csv_ballistic_status = rune_data.ballistic_status;
        csv_block_reason = rune_data.fire_block_reason;
        csv_data_age = rune_data.target_data_age_s;
        csv_cooldown = rune_data.cooldown_remaining_s;

        result.is_find_target = static_cast<bool>(rune_data.is_find_buff);
        result.is_find_buff = static_cast<bool>(rune_data.is_find_buff);
        result.target_switch_seq = rune_data.target_switch_seq;
        const bool algorithm_ready =
            static_cast<bool>(rune_data.is_enable_fire) && result.is_find_buff;
        const bool algorithm_fire_request =
            algorithm_ready && m_latest_ecs->is_ready;
        const bool gimbal_control_enabled = ControlPlane::instance().gimbal_control_enabled();
        result.is_enable_fire = algorithm_fire_request && gimbal_control_enabled &&
                                ControlPlane::instance().automatic_fire_armed();

        // RuneSendData 在未找到目标时不保证 yaw/pitch 有效，因此只在 found 后读取；
        // 角度已是车体系绝对角，与电控 0x203 同一套约定，rad → deg 不做取反。
        if (result.is_find_buff)
        {
            result.yaw = transform_tools::Angle::from_rad(rune_data.yaw).to_degree();
            result.pitch = transform_tools::Angle::from_rad(rune_data.pitch).to_degree();
        }

        // 目标跳变监测：区分正常切叶(target_switch_seq 变化)与异常单帧跳变(>2°)。
        {
            static auto jump_win_start = Clock::now();
            static bool prev_found = false;
            static double prev_yaw = 0.0, prev_pitch = 0.0;
            static std::uint64_t prev_seq = 0;
            static Clock::time_point prev_t{};
            static bool prev_has_px = false;
            static double prev_px = 0.0, prev_py = 0.0;

            static std::size_t j_found = 0, j_drops = 0, j_switches = 0, j_unexpected = 0;
            static std::size_t j_pairs = 0;
            static double j_sum_dy = 0.0, j_max_dy = 0.0;
            static double j_sum_dp = 0.0, j_max_dp = 0.0;
            static double j_max_sw = 0.0;
            static double j_max_px = 0.0;
            static std::size_t j_px_pairs = 0;
            static double j_sum_px = 0.0;

            const auto j_now = Clock::now();
            const bool cur_has_px = rune_data.has_current_pixel != 0;
            constexpr double kUnexpectedJumpDeg = 2.0;

            if (result.is_find_buff)
            {
                ++j_found;
                if (prev_found && std::isfinite(result.yaw) && std::isfinite(result.pitch))
                {
                    const double dy = std::abs(wrap_180(result.yaw - prev_yaw));
                    const double dp = std::abs(result.pitch - prev_pitch);
                    const double mag = std::hypot(dy, dp);
                    const double dt_ms = std::chrono::duration<double, std::milli>(j_now - prev_t).count();
                    const bool switched = (result.target_switch_seq != prev_seq);
                    double dpx = 0.0;
                    const bool valid_px = prev_has_px && cur_has_px;
                    if (valid_px)
                        dpx = std::hypot(rune_data.current_x - prev_px, rune_data.current_y - prev_py);

                    if (switched)
                    {
                        ++j_switches;
                        j_max_sw = std::max(j_max_sw, mag);
                        LOG(INFO) << std::fixed << std::setprecision(2)
                                  << "[JUMP][SWITCH] seq=" << prev_seq << "->" << result.target_switch_seq
                                  << " dt=" << dt_ms << "ms"
                                  << " dy=" << dy << " deg dp=" << dp << " deg"
                                  << " dpx=" << dpx << "px";
                    }
                    else
                    {
                        j_sum_dy += dy; j_max_dy = std::max(j_max_dy, dy);
                        j_sum_dp += dp; j_max_dp = std::max(j_max_dp, dp);
                        ++j_pairs;
                        if (valid_px)
                        {
                            j_sum_px += dpx;
                            j_max_px = std::max(j_max_px, dpx);
                            ++j_px_pairs;
                        }
                        if (dy > kUnexpectedJumpDeg || dp > kUnexpectedJumpDeg)
                        {
                            ++j_unexpected;
                            LOG_EVERY_N(WARNING, 5) << std::fixed << std::setprecision(2)
                                << "[JUMP][ALERT] unexpected jump! seq=" << result.target_switch_seq
                                << " dt=" << dt_ms << "ms"
                                << " dy=" << dy << "deg(" << prev_yaw << "->" << result.yaw << ")"
                                << " dp=" << dp << "deg(" << prev_pitch << "->" << result.pitch << ")"
                                << " dpx=" << dpx << "px";
                        }
                    }
                }
                prev_found = true;
                prev_yaw = result.yaw;
                prev_pitch = result.pitch;
                prev_seq = result.target_switch_seq;
                prev_t = j_now;
                prev_has_px = cur_has_px;
                prev_px = rune_data.current_x;
                prev_py = rune_data.current_y;
            }
            else
            {
                if (prev_found) ++j_drops;
                prev_found = false;
                prev_has_px = false;
            }

            const double j_win_s = std::chrono::duration<double>(j_now - jump_win_start).count();
            if (j_win_s >= 1.0)
            {
                const double avg_dy = j_pairs > 0 ? j_sum_dy / j_pairs : 0.0;
                const double avg_dp = j_pairs > 0 ? j_sum_dp / j_pairs : 0.0;
                const double avg_px = j_px_pairs > 0 ? j_sum_px / j_px_pairs : 0.0;
                LOG(INFO) << std::fixed << std::setprecision(3)
                          << "[JUMP] found=" << j_found
                          << " drops=" << j_drops
                          << " switches=" << j_switches << "(max=" << j_max_sw << "deg)"
                          << " unexpected(>" << kUnexpectedJumpDeg << "deg)=" << j_unexpected
                          << " dyaw(avg/max)=" << avg_dy << "/" << j_max_dy << "deg"
                          << " dpitch(avg/max)=" << avg_dp << "/" << j_max_dp << "deg"
                          << " dpx(avg/max)=" << std::setprecision(1) << avg_px << "/" << j_max_px << "px";
                jump_win_start = j_now;
                j_found = j_drops = j_switches = j_unexpected = j_pairs = j_px_pairs = 0;
                j_sum_dy = j_max_dy = j_sum_dp = j_max_dp = j_max_sw = j_sum_px = j_max_px = 0.0;
            }
        }
        // 实时跟踪误差统计（目标角度 vs 当前电控云台角度，统一换算到电控 0x203 约定）
        {
            static auto err_win_start = Clock::now();
            static std::size_t e_cnt = 0;
            static double e_sum_ay = 0.0, e_sum_ap = 0.0, e_sum_ar = 0.0;
            static double e_sum_y2 = 0.0, e_sum_p2 = 0.0, e_sum_r2 = 0.0;
            static double e_max_y = 0.0, e_max_p = 0.0, e_max_r = 0.0;

            const auto e_now = Clock::now();
            if (result.is_find_buff && m_latest_ecs &&
                std::isfinite(result.yaw) && std::isfinite(result.pitch))
            {
                const double tgt_yaw_ecs = -result.yaw;
                const double ey = wrap_180(tgt_yaw_ecs - m_latest_ecs->yaw);
                const double ep = result.pitch - m_latest_ecs->pitch;
                const double er = std::hypot(ey, ep);
                e_sum_ay += std::abs(ey);
                e_sum_ap += std::abs(ep);
                e_sum_ar += er;
                e_sum_y2 += ey * ey;
                e_sum_p2 += ep * ep;
                e_sum_r2 += er * er;
                e_max_y = std::max(e_max_y, std::abs(ey));
                e_max_p = std::max(e_max_p, std::abs(ep));
                e_max_r = std::max(e_max_r, er);
                ++e_cnt;
            }
            if (std::chrono::duration<double>(e_now - err_win_start).count() >= 1.0 && e_cnt > 0)
            {
                const double n = static_cast<double>(e_cnt);
                LOG(INFO) << std::fixed << std::setprecision(2)
                          << "[TRK_ERR] n=" << e_cnt
                          << " yaw(mae/rms/max)=" << (e_sum_ay / n) << "/"
                          << std::sqrt(e_sum_y2 / n) << "/" << e_max_y << "deg"
                          << " pitch(mae/rms/max)=" << (e_sum_ap / n) << "/"
                          << std::sqrt(e_sum_p2 / n) << "/" << e_max_p << "deg"
                          << " total(mae/rms/max)=" << (e_sum_ar / n) << "/"
                          << std::sqrt(e_sum_r2 / n) << "/" << e_max_r << "deg";
                err_win_start = e_now;
                e_cnt = 0;
                e_sum_ay = e_sum_ap = e_sum_ar = 0.0;
                e_sum_y2 = e_sum_p2 = e_sum_r2 = 0.0;
                e_max_y = e_max_p = e_max_r = 0.0;
            }
        }
        ControlPlane::instance().publish_fire(
            result.is_find_buff, algorithm_ready, result.is_enable_fire,
            result.yaw, result.pitch,
            rune_data.has_current_pixel != 0, rune_data.current_x, rune_data.current_y,
            rune_data.has_predicted_pixel != 0, rune_data.predicted_x, rune_data.predicted_y,
            rune_data.aim_target_mode, rune_data.ballistic_status, rune_data.fire_block_reason,
            rune_data.cooldown_remaining_s, rune_data.target_data_age_s,
            rune_data.has_rune_center_pixel != 0,
            rune_data.rune_center_x, rune_data.rune_center_y);
    }
    else
    {
        // 离开大小符模式时立即清空网页上的旧目标与开火请求。
        ControlPlane::instance().publish_pnp_centers("[]");
        ControlPlane::instance().publish_fire(
            false, false, false, 0.0, 0.0,
            false, 0.0, 0.0, false, 0.0, 0.0, 0,
            0, static_cast<int>(power_rune::FireBlockReason::NotRuneMode), 0.0, 0.0);
    }

    const bool finite = std::isfinite(result.yaw) && std::isfinite(result.pitch);
    if (!finite)
    {
        LOG(ERROR) << "[PlannerControl] non-finite rune output rejected: yaw="
                   << result.yaw << ", pitch=" << result.pitch;
        result.yaw = 0.0;
        result.pitch = 0.0;
        result.is_find_target = false;
        result.is_find_buff = false;
        result.is_enable_fire = false;
        ControlPlane::instance().publish_fire(false, false, false, 0.0, 0.0);
    }
    const auto t3 = Clock::now();

    if (m_csv_log.is_open())
    {
        const auto timestamp_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            track.timestamp.time_since_epoch()).count();
        // current 与 target 都换算到电控 0x203 约定（yaw 顺时针为正），与 publish_status 一致。
        m_csv_log << timestamp_ms << ',' << static_cast<int>(result.mode) << ','
                  << (result.is_find_buff ? 1 : 0) << ','
                  << (result.is_enable_fire ? 1 : 0) << ','
                  << (csv_algorithm_request != 0.0 ? 1 : 0) << ','
                  << (m_latest_ecs->is_ready ? 1 : 0) << ','
                  << m_latest_ecs->yaw << ',' << m_latest_ecs->pitch << ',';
        if (result.is_find_buff)
            m_csv_log << -result.yaw << ',' << result.pitch;
        else
            m_csv_log << ',';
        m_csv_log << ',' << static_cast<int>(csv_ballistic_status)
                  << ',' << static_cast<int>(csv_block_reason)
                  << ',' << csv_data_age << ',' << csv_cooldown << '\n';
        m_csv_log.flush();
    }
    const auto t4 = Clock::now();

    publish_status(result);
    m_output->push(std::move(result));
    const auto t5 = Clock::now();

    const double wecs_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double wtrk_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    const double data_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    const double csv_ms = std::chrono::duration<double, std::milli>(t4 - t3).count();
    const double tot_ms = std::chrono::duration<double, std::milli>(t5 - t2).count();
    sum_wecs += wecs_ms; max_wecs = std::max(max_wecs, wecs_ms);
    sum_wtrk += wtrk_ms; max_wtrk = std::max(max_wtrk, wtrk_ms);
    sum_data += data_ms; max_data = std::max(max_data, data_ms);
    sum_csv += csv_ms; max_csv = std::max(max_csv, csv_ms);
    sum_tot += tot_ms; max_tot = std::max(max_tot, tot_ms);
    ++count;

    const double win_s = std::chrono::duration<double>(t5 - win_start).count();
    if (win_s >= 1.0 && count > 0)
    {
        LOG(INFO) << std::fixed << std::setprecision(2)
                  << "[PROF][Planner] fps=" << (static_cast<double>(count) / win_s)
                  << " wait_ecs=" << (sum_wecs / count) << "/" << max_wecs << "ms"
                  << " wait_trk=" << (sum_wtrk / count) << "/" << max_wtrk << "ms"
                  << " rune_data=" << (sum_data / count) << "/" << max_data << "ms"
                  << " csv=" << (sum_csv / count) << "/" << max_csv << "ms"
                  << " work=" << (sum_tot / count) << "/" << max_tot << "ms";
        win_start = t5;
        sum_wecs = sum_wtrk = sum_data = sum_csv = sum_tot = 0.0;
        max_wecs = max_wtrk = max_data = max_csv = max_tot = 0.0;
        count = 0;
    }
}

} // namespace app_plugin

REGISTER_PLUGIN("PlannerControl", app_plugin::RunePlannerControl)
