#pragma once
#include <array>
#include <opencv2/opencv.hpp>
#include <vector>
#include "time/time.hpp"
#include "transform_tools/transform_tools.h"

namespace power_rune
{

enum class BallisticSolveStatus : uint8_t
{
    NotRun = 0,
    Solved = 1,
    Failed = 2,
};

enum class FireBlockReason : uint8_t
{
    None = 0,
    NoTarget = 1,
    ModeMismatch = 2,
    CriticalTimeout = 3,
    TargetDataStale = 4,
    TargetDataExpired = 5,
    BallisticFailed = 6,
    InitialCooldown = 7,
    RequestWindowCooldown = 8,
    NotRuneMode = 9,
    TrackingErrorNotConverging = 10,
};

//符的输入
struct RuneInput
{
    bool is_big_rune;// 是否是大符
    cv::Mat ori_mat;//原图
    transform_tools::TFTree tf_tree;//tf_tree
    timetool::Timestamp timestamp;//时间戳
    int cd_my_color;
    struct NNRuneInfo
    {
        cv::Point top, left, right, bottom, point_R;
        int class_id; // 0是未击打，1是已击打
        float confidence = 1.0F;
        std::array<cv::Point2f, 5> keypoints_f{}; // 0:top, 1:left, 2:R, 3:right, 4:bottom
        std::array<float, 5> keypoint_confidences{1.0F, 1.0F, 1.0F, 1.0F, 1.0F};
        bool has_float_keypoints = false;
    };
    std::vector<NNRuneInfo> nn_rune_infos;//符数据

};


//符的输出
struct RuneSendData
{
    float yaw = 0.0F;              // 需要转到的yaw
    float pitch = 0.0F;            // 需要转到的pitch
    uint8_t is_find_buff = 0;      // 是否发现能量机关
    uint8_t mode = 0;              // aim: 1   small_buuf: 2   big_buff: 3  outpost: 4   hero: 5
    uint8_t is_enable_fire = 0;    // 是否允许开火
    uint8_t aim_target_mode = 0;   // 0: 旋转叶片预测点，1: R 标旋转中心
    uint8_t has_current_pixel = 0;
    uint8_t has_rune_center_pixel = 0;
    uint8_t has_predicted_pixel = 0;
    float current_x = 0.0F;
    float current_y = 0.0F;
    float rune_center_x = 0.0F;
    float rune_center_y = 0.0F;
    float predicted_x = 0.0F;
    float predicted_y = 0.0F;
    uint8_t ballistic_status = static_cast<uint8_t>(BallisticSolveStatus::NotRun);
    uint8_t fire_block_reason = static_cast<uint8_t>(FireBlockReason::NoTarget);
    float cooldown_remaining_s = 0.0F;
    float target_data_age_s = 0.0F;
    uint32_t target_switch_seq = 0; // 目标切换或断流重捕时递增，用于下游 MPC 触发快权重切换
};


void process_power_rune(const RuneInput& input);
RuneSendData get_rune_data(bool is_big_rune);

}
