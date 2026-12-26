#pragma once

#include "common/power_rune_global.hpp"
#include "power_rune_interface.hpp"
#include "vapf_rune_plane_lock.hpp"
#include "vapf_rune_predictor.hpp"

#include <array>
#include <mutex>
#include <optional>
#include <opencv2/core.hpp>

// nx-rune 实车解耦式打符跟踪器（car_frame 为 FLU，TF 平移单位 mm，支持实车畸变去畸变）：
//   1) V-APF 各向异性竖直平面锁（浮点关键点 + 真实置信度 + 未激活叶灯臂中轴线第9点）
//   2) 轮盘运动层（全扇叶 mod 72° 逆方差融合，永不因换叶跳变）
//   3) 固定 5 槽位目标状态机（slot 0..4 独立滞回亮灭 + In-Flight 弹丸在飞预切换）
//   4) 低置信候选（0.10..0.25）经 3D 槽位先验投影门控定向召回
class VapfWheelSlotTracker
{
public:
    VapfWheelSlotTracker();

    void configure(const vapf_rune::RuneGeometryConfig &geom_cfg);
    void reset_all();
    void reset_slots();

    std::optional<RuneTarget> process(const power_rune::RuneInput &detect_input);

    // 由 RuneDecisionModule 在开火上升沿回调（跨线程安全）
    void notify_shot_fired(double t_fire_sec, double flight_time_s, double p_hit_at_fire);

    int locked_slot() const { return m_locked_slot; }
    bool is_plane_locked() const { return m_plane_locked; }

private:
    struct SlotState
    {
        bool is_lit = false;
        int lit_streak = 0;
        int unlit_streak = 0;
        double last_lit_t = -1e9;
        double first_lit_t = -1e9;
        double first_act_t = -1e9;
        double in_flight_until_t = -1e9;
        double last_conf = 0.0;
    };

    void consume_pending_fire_events(double current_t_sec);
    int select_best_available_slot(double t_sec, int direction) const;

    vapf_rune::RuneGeometryConfig m_geom_cfg;
    vapf_rune::AnisotropicUprightPlaneLock m_plane_lock;
    vapf_rune::VAPFRunePhasePredictor m_predictor;

    bool m_is_big_rune = true;
    bool m_plane_locked = false;

    std::array<SlotState, 5> m_slots{};
    int m_locked_slot = -1;
    double m_last_switch_t = -1e9;
    double m_last_wheel_t = -1e9;
    bool m_has_locked_obs = false;
    double m_last_locked_theta = 0.0;
    double m_last_locked_t = -1e9;

    // 初始观察期（默认 10s，来自 power_rune.json: vapf_initial_observe_time_s）
    bool m_has_obs_start = false;
    double m_obs_start_t = 0.0;
    double m_last_obs_t = 0.0;

    std::mutex m_fire_mutex;
    bool m_has_pending_fire = false;
    double m_pending_fire_t = 0.0;
    double m_pending_flight_s = 0.27;
    double m_pending_p_hit = 0.0;
};
