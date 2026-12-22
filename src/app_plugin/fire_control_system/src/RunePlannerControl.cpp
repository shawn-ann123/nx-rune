#include "RunePlannerControl.hpp"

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
    if (!m_initialized)
        initialize(context);

    // 严格保持参考流程：先等待最新 ECS，再等待本轮 TrackResult。
    m_latest_ecs = *m_ecs_input->wait_next();
    const TrackResult track = m_track_input->wait_pop();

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

    publish_status(result);
    m_output->push(std::move(result));
}

} // namespace app_plugin

REGISTER_PLUGIN("PlannerControl", app_plugin::RunePlannerControl)
