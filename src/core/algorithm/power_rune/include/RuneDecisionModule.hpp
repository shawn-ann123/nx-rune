#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include "PowerRuneBallisticModel.hpp"
#include "common/power_rune_global.hpp"
#include "power_rune_interface.hpp"

//符的火控决策器(小符/大符共用一套决策状态机，弹道模型在 get_send_data 中按模式分流)
class RuneDecisionModule
{
public:
    RuneDecisionModule();

    //更新决策器状态
    void update_decision_module(std::vector<RuneTarget> &&rune_targets);
    void set_projection_context(const transform_tools::TFTree &tf_tree);

    //获取火控决策所需的结构体
    power_rune::RuneSendData get_send_data(bool is_big_rune);

    // 开火上升沿回调（通知 5 槽位状态机进入弹丸在飞 InFlight 状态）
    using ShotFiredCallback = std::function<void(double t_fire_sec, double flight_time_s, double p_hit)>;
    void set_shot_fired_callback(ShotFiredCallback cb) { m_shot_fired_callback = std::move(cb); }

    //传入符心，起始向量，转轴，半径，相位。得到靶心
    static inline Eigen::Vector3d calculate_armor_module_center(
        const Eigen::Vector3d &rune_center,  // 符心
        const Eigen::Vector3d &start_vector, // 0 相位方向（需在符平面内）
        const Eigen::Vector3d &plane_normal, // 转轴 / 平面法向（单位向量）
        double rune_radius,                  // 半径
        double phase                         // 相位（rad）
    );

private:
    const char *decision_config_key(bool is_big_rune) const;//根据大小符选择对应的决策配置
    uint8_t rune_mode(bool is_big_rune) const;//根据大小符选择发送模式
    const char *log_prefix(bool is_big_rune) const;//日志前缀

    void solve_ballistic(const RuneTarget &rune_target, double algorithmic_time, bool is_big_rune, bool aim_rune_center_only = false, bool fire_gate_passed = true);//统一弹道求解入口
    void solve_small_rune_ballistic(const RuneTarget &rune_target, double algorithmic_time, bool aim_rune_center_only = false);//小符运动方程
    void solve_big_rune_ballistic(const RuneTarget &rune_target, double algorithmic_time, bool aim_rune_center_only = false, bool fire_gate_passed = true);//大符运动方程
    double compensate_pitch(const Eigen::Vector3d &predict_armor_center);//由于弹道不拟合，所以需要对pitch进行补偿
    void recover2rune_center(const RuneTarget &rune_target, bool is_big_rune,double cap2now_interval);//超时后退化为指向符心
    inline void reset_cooldown();//重置冷却
    inline void reset_cooldown_for_target_switch();//切换扇叶只清剩余冷却，保留初始禁射与重捕冷却
    inline void apply_reacquire_cooldown(bool is_big_rune);//目标从无到有时等跟踪稳定再开火
    void reset_big_tracking_error_gate();//重置大符跟踪误差收敛计数
    void update_big_tracking_error_gate(double phase_residual);//更新大符跟踪误差收敛窗口
    bool need_change_target();//是否需要切换目标
    std::optional<cv::Point2f> project_car_point(const Eigen::Vector3d &point) const;
    void set_current_pixel(const Eigen::Vector3d &point);
    void set_rune_center_pixel(const Eigen::Vector3d &point);
    void set_predicted_pixel(const Eigen::Vector3d &point);

    std::mutex m_data_mutex;//用于保护变量的访问，支持get_send_data函数的跨线程使用
    RuneTarget m_rune_target;//滤波器计算出的目标，同时也是上一次的目标
    foxglove::Time m_built_time;//建立这个决策器的时间(即连续追踪的符叶)
    std::deque<RuneTarget> m_pending_targets;//大符切换目标时的缓存
    bool m_is_valid = false;//是否是有效的决策器，即是否是通过数据构建且数据没有严重超时。
    bool m_is_big_rune = false;//当前跟踪目标对应的大/小符模式
    bool m_target_data_fresh = false;//上一帧是否拿到新鲜目标数据；断流后重新变新鲜时需重新套初始冷却
    bool m_is_pending_target_switch = false;//大符检测到疑似目标切换、等待确认期间立即禁射
    std::uint32_t m_target_switch_seq = 0;//目标切换或重捕版本号
    bool m_big_fire_gate_passed = false;//大符弹道解算成功后是否满足跟踪误差窗口门限
    bool m_big_use_tracking_error_fire_gate = false;//是否启用新的大符跟踪误差收敛开火策略
    std::deque<double> m_big_tracking_error_window;//大符相位预测残差滑动窗口
    power_rune::RuneSendData m_send_data{};//发送的数据(不需要保护,因为只有get_send_data会进行读写)
    transform_tools::TFTree m_projection_tf_tree;
    transform_tools::TFTree m_active_projection_tf_tree;
    bool m_projection_context_valid = false;
    bool m_active_projection_valid = false;
    foxglove::Time m_send_time;//发送数据的时间
    std::atomic<double> m_fire_remaining_time;//已经连续开火的时间
    std::atomic<double> m_fire_enable_time_until;//距离fire_enable还有多久(冷却)
    // 0: 无冷却，1: 新目标初始冷却，2: 单次请求窗口后的循环冷却。
    std::atomic<uint8_t> m_fire_cooldown_kind{0};
    double m_last_flight_time_s = 0.27;
    bool m_prev_enable_fire = false;
    ShotFiredCallback m_shot_fired_callback;
};
