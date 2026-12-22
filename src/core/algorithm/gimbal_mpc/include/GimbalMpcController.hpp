#pragma once

#include <cstdint>
#include <string>

#include "second_order_position_mpc.h"

namespace gimbal_mpc
{

enum class ControlMode : std::uint8_t
{
    Hold = 0,
    SmoothTrack = 1,
    FastSwitch = 2,
};

struct AxisMpcConfig
{
    bool enabled = true;
    bool wrap_180 = false;
    double min_deg = -180.0;
    double max_deg = 180.0;
    double feedback_lpf_alpha = 0.85;

    // 触发与退出快权重 MPC 的门限
    double step_jump_trigger_deg = 6.0;
    double settle_error_deg = 1.5;
    int settle_confirm_steps = 3;
    double max_fast_switch_s = 0.35;

    rm::SecondOrderPositionMPCConfig smooth{};
    rm::SecondOrderPositionMPCConfig fast{};
};

struct GimbalMpcConfig
{
    bool enabled = true;
    double dt_s = 0.01;  // 100 Hz
    AxisMpcConfig yaw{};
    AxisMpcConfig pitch{};

    static GimbalMpcConfig make_default();
    static GimbalMpcConfig load_from_json(const std::string &path);
};

struct AxisOutput
{
    double command_deg = 0.0;
    double estimated_rate_deg_s = 0.0;
    ControlMode mode = ControlMode::Hold;
};

struct GimbalMpcOutput
{
    AxisOutput yaw{};
    AxisOutput pitch{};
};

class AxisMpcChannel
{
public:
    void configure(const AxisMpcConfig &config);
    void reset(double measured_deg, double measured_rate_deg_s = 0.0);

    AxisOutput update(
        bool active,
        bool force_fast_switch,
        double target_deg,
        double target_rate_deg_s,
        double measured_deg,
        double dt_s);

    ControlMode mode() const { return m_mode; }

private:
    double angle_diff(double target_deg, double reference_deg) const;
    double normalize_output(double deg) const;
    double estimate_rate(double measured_deg, double dt_s);
    Eigen::VectorXd build_preview_trajectory(
        double target_deg,
        double target_rate_deg_s,
        int horizon,
        double model_dt_s) const;

    AxisMpcConfig m_config{};
    rm::SecondOrderPositionMPC m_smooth_mpc;
    rm::SecondOrderPositionMPC m_fast_mpc;

    ControlMode m_mode = ControlMode::Hold;
    bool m_was_active = false;
    bool m_has_prev_measured = false;
    bool m_has_prev_target = false;
    double m_prev_measured_deg = 0.0;
    double m_prev_target_deg = 0.0;
    double m_filtered_rate_deg_s = 0.0;
    double m_last_command_deg = 0.0;
    int m_settle_count = 0;
    double m_fast_switch_elapsed_s = 0.0;
};

class GimbalMpcController
{
public:
    void configure(const GimbalMpcConfig &config);
    void reset(double measured_yaw_deg, double measured_pitch_deg);

    GimbalMpcOutput update(
        bool active,
        std::uint64_t target_switch_seq,
        double target_yaw_deg,
        double target_pitch_deg,
        double target_yaw_rate_deg_s,
        double target_pitch_rate_deg_s,
        double measured_yaw_deg,
        double measured_pitch_deg,
        double dt_s);

    bool enabled() const { return m_config.enabled; }
    const GimbalMpcConfig &config() const { return m_config; }

private:
    GimbalMpcConfig m_config{};
    AxisMpcChannel m_yaw;
    AxisMpcChannel m_pitch;
    bool m_has_switch_seq = false;
    std::uint64_t m_last_switch_seq = 0;
};

}  // namespace gimbal_mpc
