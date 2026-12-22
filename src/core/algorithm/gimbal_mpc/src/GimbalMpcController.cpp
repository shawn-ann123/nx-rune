#include "GimbalMpcController.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>

#include <glog/logging.h>
#include <opencv2/core.hpp>

namespace gimbal_mpc
{
namespace
{

double clamp_double(double v, double lo, double hi)
{
    return std::max(lo, std::min(v, hi));
}

double wrap_180(double deg)
{
    double r = std::fmod(deg + 180.0, 360.0);
    if (r < 0.0) r += 360.0;
    return r - 180.0;
}

template <typename T>
void read_opt(const cv::FileNode &node, const char *key, T &out)
{
    if (node.empty() || !node.isMap()) return;
    const cv::FileNode child = node[key];
    if (!child.empty()) child >> out;
}

void read_bool_opt(const cv::FileNode &node, const char *key, bool &out)
{
    if (node.empty() || !node.isMap()) return;
    const cv::FileNode child = node[key];
    if (!child.empty()) out = static_cast<int>(child) != 0;
}

void load_profile_node(const cv::FileNode &node, rm::SecondOrderPositionMPCConfig &cfg)
{
    if (node.empty() || !node.isMap()) return;
    read_opt(node, "horizon", cfg.horizon);
    read_opt(node, "track_q", cfg.track_q);
    read_opt(node, "rate_q", cfg.rate_q);
    read_opt(node, "command_q", cfg.command_q);
    read_bool_opt(node, "command_track_target", cfg.command_track_target);
    read_opt(node, "delta_r", cfg.delta_r);
    read_opt(node, "max_rate_deg_s", cfg.max_rate_deg_s);
    read_opt(node, "max_lead_deg", cfg.max_lead_deg);
    read_bool_opt(node, "moving_command_bounds", cfg.moving_command_bounds);
    read_opt(node, "max_state_rate_deg_s", cfg.max_state_rate_deg_s);
    read_opt(node, "output_stage_ratio", cfg.output_stage_ratio);
}

void load_axis_node(const cv::FileNode &node, double dt_s, AxisMpcConfig &axis)
{
    if (node.empty() || !node.isMap()) return;
    read_bool_opt(node, "enabled", axis.enabled);
    read_bool_opt(node, "wrap_180", axis.wrap_180);
    read_opt(node, "min_deg", axis.min_deg);
    read_opt(node, "max_deg", axis.max_deg);
    read_opt(node, "feedback_lpf_alpha", axis.feedback_lpf_alpha);
    read_opt(node, "step_jump_trigger_deg", axis.step_jump_trigger_deg);
    read_opt(node, "settle_error_deg", axis.settle_error_deg);
    read_opt(node, "settle_confirm_steps", axis.settle_confirm_steps);
    read_opt(node, "max_fast_switch_s", axis.max_fast_switch_s);

    double input_gain = axis.smooth.input_gain;
    double wn_rad_s = axis.smooth.wn_rad_s;
    double zeta = axis.smooth.zeta;
    double input_lag_s = axis.smooth.input_lag_s;
    const cv::FileNode plant = node["plant"];
    read_opt(plant, "input_gain", input_gain);
    read_opt(plant, "wn_rad_s", wn_rad_s);
    read_opt(plant, "zeta", zeta);
    read_opt(plant, "input_lag_s", input_lag_s);

    axis.smooth.model_dt_s = dt_s;
    axis.smooth.input_gain = input_gain;
    axis.smooth.wn_rad_s = wn_rad_s;
    axis.smooth.zeta = zeta;
    axis.smooth.input_lag_s = input_lag_s;

    axis.fast.model_dt_s = dt_s;
    axis.fast.input_gain = input_gain;
    axis.fast.wn_rad_s = wn_rad_s;
    axis.fast.zeta = zeta;
    axis.fast.input_lag_s = input_lag_s;

    load_profile_node(node["smooth"], axis.smooth);
    load_profile_node(node["fast_switch"], axis.fast);
}

}  // namespace

GimbalMpcConfig GimbalMpcConfig::make_default()
{
    GimbalMpcConfig cfg;
    cfg.enabled = true;
    cfg.dt_s = 0.01;  // 100 Hz

    // Yaw：沿用实车辨识参数 (K=0.947152, wn=49.832588, zeta=0.534690)
    cfg.yaw.enabled = true;
    cfg.yaw.wrap_180 = true;
    cfg.yaw.min_deg = -180.0;
    cfg.yaw.max_deg = 180.0;
    cfg.yaw.feedback_lpf_alpha = 0.87;
    cfg.yaw.step_jump_trigger_deg = 6.0;
    cfg.yaw.settle_error_deg = 1.5;
    cfg.yaw.settle_confirm_steps = 3;
    cfg.yaw.max_fast_switch_s = 0.35;

    cfg.yaw.smooth.model_dt_s = cfg.dt_s;
    cfg.yaw.smooth.horizon = 20;
    cfg.yaw.smooth.track_q = 3200.0;
    cfg.yaw.smooth.rate_q = 0.0;
    cfg.yaw.smooth.command_q = 1000.0;
    cfg.yaw.smooth.delta_r = 25000.0;
    cfg.yaw.smooth.input_gain = 0.947152;
    cfg.yaw.smooth.wn_rad_s = 49.832588;
    cfg.yaw.smooth.zeta = 0.534690;
    cfg.yaw.smooth.input_lag_s = 0.0;
    cfg.yaw.smooth.max_rate_deg_s = 360.0;
    cfg.yaw.smooth.max_lead_deg = 4.0;
    cfg.yaw.smooth.max_state_rate_deg_s = 720.0;

    cfg.yaw.fast = cfg.yaw.smooth;
    cfg.yaw.fast.horizon = 15;
    cfg.yaw.fast.track_q = 6000.0;
    cfg.yaw.fast.command_q = 500.0;
    cfg.yaw.fast.delta_r = 2000.0;
    cfg.yaw.fast.max_rate_deg_s = 540.0;
    cfg.yaw.fast.max_lead_deg = 18.0;

    // Pitch：同步启用，保守默认动力学参数（待使用测参程序实测替换）
    cfg.pitch.enabled = true;
    cfg.pitch.wrap_180 = false;
    cfg.pitch.min_deg = -45.0;
    cfg.pitch.max_deg = 45.0;
    cfg.pitch.feedback_lpf_alpha = 0.85;
    cfg.pitch.step_jump_trigger_deg = 4.0;
    cfg.pitch.settle_error_deg = 1.2;
    cfg.pitch.settle_confirm_steps = 3;
    cfg.pitch.max_fast_switch_s = 0.35;

    cfg.pitch.smooth.model_dt_s = cfg.dt_s;
    cfg.pitch.smooth.horizon = 20;
    cfg.pitch.smooth.track_q = 2800.0;
    cfg.pitch.smooth.rate_q = 0.0;
    cfg.pitch.smooth.command_q = 900.0;
    cfg.pitch.smooth.delta_r = 22000.0;
    cfg.pitch.smooth.input_gain = 1.0;
    cfg.pitch.smooth.wn_rad_s = 32.0;
    cfg.pitch.smooth.zeta = 0.75;
    cfg.pitch.smooth.input_lag_s = 0.0;
    cfg.pitch.smooth.max_rate_deg_s = 240.0;
    cfg.pitch.smooth.max_lead_deg = 3.5;
    cfg.pitch.smooth.max_state_rate_deg_s = 480.0;

    cfg.pitch.fast = cfg.pitch.smooth;
    cfg.pitch.fast.horizon = 15;
    cfg.pitch.fast.track_q = 5500.0;
    cfg.pitch.fast.command_q = 450.0;
    cfg.pitch.fast.delta_r = 1800.0;
    cfg.pitch.fast.max_rate_deg_s = 360.0;
    cfg.pitch.fast.max_lead_deg = 14.0;

    return cfg;
}

GimbalMpcConfig GimbalMpcConfig::load_from_json(const std::string &path)
{
    GimbalMpcConfig cfg = make_default();
    if (path.empty() || !std::filesystem::exists(path))
    {
        LOG(WARNING) << "[GimbalMPC] config not found, using built-in defaults: " << path;
        return cfg;
    }

    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened())
    {
        LOG(WARNING) << "[GimbalMPC] failed to open config, using defaults: " << path;
        return cfg;
    }

    const cv::FileNode root = fs["gimbal_mpc"];
    if (root.empty() || !root.isMap())
    {
        LOG(WARNING) << "[GimbalMPC] missing 'gimbal_mpc' object, using defaults: " << path;
        return cfg;
    }

    read_bool_opt(root, "enabled", cfg.enabled);
    read_opt(root, "dt_s", cfg.dt_s);
    cfg.dt_s = clamp_double(cfg.dt_s, 0.001, 0.05);

    load_axis_node(root["yaw"], cfg.dt_s, cfg.yaw);
    load_axis_node(root["pitch"], cfg.dt_s, cfg.pitch);
    return cfg;
}

void AxisMpcChannel::configure(const AxisMpcConfig &config)
{
    m_config = config;
    m_smooth_mpc.configure(m_config.smooth);
    m_fast_mpc.configure(m_config.fast);
}

void AxisMpcChannel::reset(double measured_deg, double measured_rate_deg_s)
{
    const double clean_meas = std::isfinite(measured_deg) ? measured_deg : 0.0;
    const double clean_rate = std::isfinite(measured_rate_deg_s) ? measured_rate_deg_s : 0.0;
    m_smooth_mpc.reset(clean_meas, clean_rate);
    m_fast_mpc.reset(clean_meas, clean_rate);
    m_mode = ControlMode::Hold;
    m_was_active = false;
    m_has_prev_measured = true;
    m_has_prev_target = false;
    m_prev_measured_deg = clean_meas;
    m_prev_target_deg = clean_meas;
    m_filtered_rate_deg_s = clean_rate;
    m_last_command_deg = normalize_output(clean_meas);
    m_settle_count = 0;
    m_fast_switch_elapsed_s = 0.0;
}

double AxisMpcChannel::angle_diff(double target_deg, double reference_deg) const
{
    const double diff = target_deg - reference_deg;
    return m_config.wrap_180 ? wrap_180(diff) : diff;
}

double AxisMpcChannel::normalize_output(double deg) const
{
    const double wrapped = m_config.wrap_180 ? wrap_180(deg) : deg;
    return clamp_double(wrapped, m_config.min_deg, m_config.max_deg);
}

double AxisMpcChannel::estimate_rate(double measured_deg, double dt_s)
{
    if (!m_has_prev_measured || dt_s <= 1e-4)
    {
        m_prev_measured_deg = measured_deg;
        m_has_prev_measured = true;
        return m_filtered_rate_deg_s;
    }

    const double raw_rate = angle_diff(measured_deg, m_prev_measured_deg) / dt_s;
    const double alpha = clamp_double(m_config.feedback_lpf_alpha, 0.0, 1.0);
    m_filtered_rate_deg_s = alpha * raw_rate + (1.0 - alpha) * m_filtered_rate_deg_s;
    const double limit = std::max(m_config.smooth.max_state_rate_deg_s, m_config.fast.max_state_rate_deg_s);
    if (limit > 0.0)
    {
        m_filtered_rate_deg_s = clamp_double(m_filtered_rate_deg_s, -limit, limit);
    }
    m_prev_measured_deg = measured_deg;
    return m_filtered_rate_deg_s;
}

Eigen::VectorXd AxisMpcChannel::build_preview_trajectory(
    double target_deg,
    double target_rate_deg_s,
    int horizon,
    double model_dt_s) const
{
    const int n = std::max(horizon, 4);
    Eigen::VectorXd traj(n);
    const double rate = std::isfinite(target_rate_deg_s) ? target_rate_deg_s : 0.0;
    for (int i = 0; i < n; ++i)
    {
        const double pred = target_deg + rate * (static_cast<double>(i) * model_dt_s);
        traj(i) = m_config.wrap_180 ? wrap_180(pred) : clamp_double(pred, m_config.min_deg, m_config.max_deg);
    }
    return traj;
}

AxisOutput AxisMpcChannel::update(
    bool active,
    bool force_fast_switch,
    double target_deg,
    double target_rate_deg_s,
    double measured_deg,
    double dt_s)
{
    AxisOutput out;
    const double safe_dt = clamp_double(dt_s, 1e-3, 0.05);
    const double est_rate = estimate_rate(measured_deg, safe_dt);
    out.estimated_rate_deg_s = est_rate;

    if (!active || !std::isfinite(target_deg))
    {
        m_mode = ControlMode::Hold;
        m_was_active = false;
        m_has_prev_target = false;
        m_settle_count = 0;
        m_fast_switch_elapsed_s = 0.0;
        out.command_deg = normalize_output(measured_deg);
        out.mode = ControlMode::Hold;
        return out;
    }

    if (!m_config.enabled)
    {
        m_mode = ControlMode::SmoothTrack;
        m_was_active = true;
        m_prev_target_deg = target_deg;
        m_has_prev_target = true;
        m_last_command_deg = normalize_output(target_deg);
        out.command_deg = m_last_command_deg;
        out.mode = ControlMode::SmoothTrack;
        return out;
    }

    const bool newly_acquired = !m_was_active;
    const bool large_step_jump =
        m_has_prev_target &&
        std::fabs(angle_diff(target_deg, m_prev_target_deg)) >= m_config.step_jump_trigger_deg;

    if (newly_acquired || force_fast_switch || large_step_jump)
    {
        m_mode = ControlMode::FastSwitch;
        m_settle_count = 0;
        m_fast_switch_elapsed_s = 0.0;
        m_fast_mpc.reset(measured_deg, est_rate);
    }

    double cmd_deg = target_deg;
    if (m_mode == ControlMode::FastSwitch)
    {
        const Eigen::VectorXd ref_traj = build_preview_trajectory(
            target_deg, target_rate_deg_s, m_config.fast.horizon, m_config.fast.model_dt_s);
        const Eigen::VectorXd rate_traj = Eigen::VectorXd::Constant(
            ref_traj.size(), std::isfinite(target_rate_deg_s) ? target_rate_deg_s : 0.0);
        cmd_deg = m_fast_mpc.updateTrajectory(ref_traj, rate_traj, measured_deg, est_rate, safe_dt);

        m_fast_switch_elapsed_s += safe_dt;
        const double err_deg = std::fabs(angle_diff(target_deg, measured_deg));
        if (err_deg <= m_config.settle_error_deg)
        {
            ++m_settle_count;
        }
        else
        {
            m_settle_count = 0;
        }

        if (m_settle_count >= std::max(1, m_config.settle_confirm_steps) ||
            m_fast_switch_elapsed_s >= m_config.max_fast_switch_s)
        {
            m_mode = ControlMode::SmoothTrack;
            m_settle_count = 0;
            m_fast_switch_elapsed_s = 0.0;
            m_smooth_mpc.reset(measured_deg, est_rate);
        }
    }
    else
    {
        m_mode = ControlMode::SmoothTrack;
        const Eigen::VectorXd ref_traj = build_preview_trajectory(
            target_deg, target_rate_deg_s, m_config.smooth.horizon, m_config.smooth.model_dt_s);
        const Eigen::VectorXd rate_traj = Eigen::VectorXd::Constant(
            ref_traj.size(), std::isfinite(target_rate_deg_s) ? target_rate_deg_s : 0.0);
        cmd_deg = m_smooth_mpc.updateTrajectory(ref_traj, rate_traj, measured_deg, est_rate, safe_dt);
    }

    m_was_active = true;
    m_prev_target_deg = target_deg;
    m_has_prev_target = true;
    m_last_command_deg = normalize_output(cmd_deg);

    out.command_deg = m_last_command_deg;
    out.mode = m_mode;
    return out;
}

void GimbalMpcController::configure(const GimbalMpcConfig &config)
{
    m_config = config;
    m_yaw.configure(m_config.yaw);
    m_pitch.configure(m_config.pitch);
}

void GimbalMpcController::reset(double measured_yaw_deg, double measured_pitch_deg)
{
    m_yaw.reset(measured_yaw_deg, 0.0);
    m_pitch.reset(measured_pitch_deg, 0.0);
    m_has_switch_seq = false;
    m_last_switch_seq = 0;
}

GimbalMpcOutput GimbalMpcController::update(
    bool active,
    std::uint64_t target_switch_seq,
    double target_yaw_deg,
    double target_pitch_deg,
    double target_yaw_rate_deg_s,
    double target_pitch_rate_deg_s,
    double measured_yaw_deg,
    double measured_pitch_deg,
    double dt_s)
{
    GimbalMpcOutput out;
    if (!m_config.enabled)
    {
        out.yaw.command_deg = m_config.yaw.wrap_180
            ? clamp_double(wrap_180(target_yaw_deg), m_config.yaw.min_deg, m_config.yaw.max_deg)
            : clamp_double(target_yaw_deg, m_config.yaw.min_deg, m_config.yaw.max_deg);
        out.pitch.command_deg = clamp_double(target_pitch_deg, m_config.pitch.min_deg, m_config.pitch.max_deg);
        out.yaw.mode = active ? ControlMode::SmoothTrack : ControlMode::Hold;
        out.pitch.mode = active ? ControlMode::SmoothTrack : ControlMode::Hold;
        return out;
    }

    const bool switch_triggered = m_has_switch_seq && (target_switch_seq != m_last_switch_seq);
    if (active)
    {
        m_last_switch_seq = target_switch_seq;
        m_has_switch_seq = true;
    }
    else
    {
        m_has_switch_seq = false;
    }

    out.yaw = m_yaw.update(
        active, switch_triggered, target_yaw_deg, target_yaw_rate_deg_s, measured_yaw_deg, dt_s);
    out.pitch = m_pitch.update(
        active, switch_triggered, target_pitch_deg, target_pitch_rate_deg_s, measured_pitch_deg, dt_s);
    return out;
}

}  // namespace gimbal_mpc
