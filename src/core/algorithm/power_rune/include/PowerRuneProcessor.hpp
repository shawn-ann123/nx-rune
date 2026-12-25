#pragma once
#include <cstdint>

#include "RuneObservationRefiner.hpp"
#include "PowerRunePlane.hpp"
#include "PhaseMotionEstimator.hpp"
#include "RuneDecisionModule.hpp"
#include "power_rune_interface.hpp"
#include "VapfWheelSlotTracker.hpp"
#include "vapf_rune_pipeline.hpp"
class PowerRuneProcessor
{
public:
    PowerRuneProcessor(RuneDecisionModule &rune_decision_module);
    void process_power_rune(const power_rune::RuneInput &detect_input);

private:
    // 每秒汇总一次各道门的拒帧数，用于定位有效目标率低的原因。
    struct GateStats
    {
        std::uint64_t frames = 0;
        std::uint64_t nn_empty = 0;
        std::uint64_t view_empty = 0;
        std::uint64_t blade_empty = 0;
        // construct_blade 之后逐片统计：状态标签 + 三件轮廓是否满足投影准入
        std::uint64_t blades = 0;
        std::uint64_t inactive_usable = 0;
        std::uint64_t inactive_unusable = 0;
        // 未激活片不可投影的模块来源，允许一件轮廓同时计入多项
        std::uint64_t unusable_armor = 0;
        std::uint64_t unusable_light_arm = 0;
        std::uint64_t unusable_R = 0;
        // 灯臂不可用的细分原因，允许重叠
        std::uint64_t la_missing = 0;
        std::uint64_t la_solidity = 0;
        std::uint64_t la_aspect = 0;
        std::uint64_t la_vert_low = 0;
        std::uint64_t la_vert_high = 0;
        std::uint64_t la_border = 0;
        std::uint64_t activated = 0;
        std::uint64_t plane_invalid = 0;
        std::uint64_t pieces_empty = 0;
        std::uint64_t pieces_multi = 0;
        std::uint64_t pieces_ok = 0;
        std::uint64_t filter_none = 0;
        std::uint64_t decision = 0;
        std::int64_t last_log_ms = 0;
    };
    GateStats m_gate_stats;
    void flush_gate_stats();
    void process_vapf_fused(const power_rune::RuneInput &detect_input, std::string &pnp_centers_out);

    RuneObservation convert2rune_observation(const power_rune::RuneInput &detect_input);//构建符链路的结构体
    RuneObservationRefiner m_rune_observation_refiner;
    PowerRunePlane m_power_rune_plane;
    PhaseMotionEstimator m_phase_motion_estimator;
    RuneDecisionModule &m_rune_decision_module;
    std::vector<RuneTarget> m_debug_rune_targets;

    // 融合解算器（浮点关键点 -> V-APF 平面锁 + 轮盘运动层 + 5槽位状态机(InFlight预切换) -> 深大决策/弹道）
    bool m_use_vapf_fused = true;
    vapf_rune::RuneGeometryConfig m_vapf_geom_cfg;
    VapfWheelSlotTracker m_wheel_slot_tracker;
};
