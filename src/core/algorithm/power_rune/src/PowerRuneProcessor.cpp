#include "PowerRuneProcessor.hpp"
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>
#include "PnPVariable.hpp"
#include "control_plane.hpp"
#include "json.hpp"
#include "common/PowerRuneDiagnostics.hpp"
#include "img_viz.hpp"
#include "common/power_rune_function.hpp"
#include <glog/logging.h>

namespace
{
// 将车系下的 PnP 中心换算到云台系，并按当前相机外参投影回像素。图像坐标缺省时只给三维值。
std::string pnp_centers_json(const InactiveTargets &targets,
                             const transform_tools::TFTree &tf_tree)
{
    if (targets.rune_pieces.empty())
        return "[]";

    const transform_tools::TF gimbal_from_car =
        tf_tree.calculate_relative_TF(gimbal_frame, car_frame);
    const transform_tools::TF camera_from_car =
        tf_tree.calculate_relative_TF(camera_frame, car_frame);
    const Eigen::Matrix3d gimbal_rotation = gimbal_from_car.get_rotation();
    const Eigen::Vector3d gimbal_offset = gimbal_from_car.get_offset() * 0.001;
    const Eigen::Matrix3d camera_rotation = camera_from_car.get_rotation();
    const Eigen::Vector3d camera_offset = camera_from_car.get_offset() * 0.001;

    std::ostringstream out;
    out << '[';
    bool first = true;
    const auto append = [&](const std::string &label, const Eigen::Vector3d &car_point)
    {
        if (!car_point.allFinite()) return;
        const Eigen::Vector3d gimbal_point = gimbal_rotation * car_point + gimbal_offset;
        const Eigen::Vector3d camera_point = camera_rotation * car_point + camera_offset;
        if (!first) out << ',';
        first = false;
        out << "{\"label\":\"" << label << "\",\"gimbal\":{\"x\":" << std::fixed
            << std::setprecision(4) << gimbal_point.x() << ",\"y\":" << gimbal_point.y()
            << ",\"z\":" << gimbal_point.z() << '}';
        if (camera_point.z() > 1e-6)
        {
            const std::vector<cv::Point3d> object{
                {camera_point.x(), camera_point.y(), camera_point.z()}};
            std::vector<cv::Point2d> image;
            cv::projectPoints(object, cv::Vec3d::all(0.0), cv::Vec3d::all(0.0), CAM, DIS, image);
            if (!image.empty() && std::isfinite(image.front().x) && std::isfinite(image.front().y))
                out << ",\"pixel\":{\"x\":" << std::setprecision(1) << image.front().x
                    << ",\"y\":" << image.front().y << '}';
        }
        out << '}';
    };

    append("符心", targets.rune_pieces.front().rune_center);
    for (std::size_t i = 0; i < targets.rune_pieces.size(); ++i)
        append("符叶" + std::to_string(i + 1), targets.rune_pieces[i].armor_center);
    out << ']';
    return out.str();
}

// 每帧结算一次 PnP 中心列表，任何提前返回都发布空列表，避免网页残留上一帧的中心。
struct PnpCenterPublisher
{
    std::string json = "[]";
    ~PnpCenterPublisher() { ControlPlane::instance().publish_pnp_centers(std::move(json)); }
};
} // namespace

PowerRuneProcessor::PowerRuneProcessor(RuneDecisionModule &rune_decision_module)
    : m_rune_decision_module(rune_decision_module)
{
    const cv::FileNode vapf_node = J_POWER_RUNE.config_["vapf_fused"];
    if (!vapf_node.empty() && vapf_node.isMap())
    {
        if (!vapf_node["enabled"].empty())
            m_use_vapf_fused = static_cast<int>(vapf_node["enabled"]) != 0;
        if (!vapf_node["r_arm_m"].empty())
            m_vapf_geom_cfg.r_arm_m = static_cast<double>(vapf_node["r_arm_m"]);
        if (!vapf_node["r_ring_m"].empty())
            m_vapf_geom_cfg.r_ring_m = static_cast<double>(vapf_node["r_ring_m"]);
        if (!vapf_node["z_r_offset_m"].empty())
            m_vapf_geom_cfg.z_r_offset_m = static_cast<double>(vapf_node["z_r_offset_m"]);
    }
    m_wheel_slot_tracker.configure(m_vapf_geom_cfg);
    m_rune_decision_module.set_shot_fired_callback(
        [this](double t_fire_sec, double flight_time_s, double p_hit) {
            m_wheel_slot_tracker.notify_shot_fired(t_fire_sec, flight_time_s, p_hit);
        });
    LOG(INFO) << "[PowerRuneProcessor] initialized; vapf_wheel_slot=" << (m_use_vapf_fused ? 1 : 0)
              << " (traditional_vision=" << (m_use_vapf_fused ? "OFF" : "ON") << ")"
              << ", r_arm_m=" << m_vapf_geom_cfg.r_arm_m
              << ", r_ring_m=" << m_vapf_geom_cfg.r_ring_m
              << ", z_r_offset_m=" << m_vapf_geom_cfg.z_r_offset_m;
}

void PowerRuneProcessor::process_vapf_fused(const power_rune::RuneInput &detect_input,
                                            std::string &pnp_centers_out)
{
    for (const auto &info : detect_input.nn_rune_infos)
    {
        ++m_gate_stats.blades;
        if (info.class_id != 0)
            ++m_gate_stats.activated;
        else
            ++m_gate_stats.inactive_usable;
    }

    std::optional<RuneTarget> target_opt = m_wheel_slot_tracker.process(detect_input);
    if (!target_opt.has_value())
    {
        ++m_gate_stats.filter_none;
        return;
    }

    ++m_gate_stats.pieces_ok;
    RuneTarget target = std::move(target_opt.value());

    // 发布 PnP 中心给网页调参台（坐标已在 nx-rune car_frame FLU 下）
    InactiveTargets inactive_viz;
    inactive_viz.is_big_rune = detect_input.is_big_rune;
    inactive_viz.is_vaild = true;
    inactive_viz.rune_pieces.push_back({target.rune_center, target.armor_module_center});
    pnp_centers_out = pnp_centers_json(inactive_viz, detect_input.tf_tree);

    // 1 Hz 重投影对齐诊断：直接对比 PnP 投影像素 vs 神经网络检测关键点像素
    {
        static auto pnp_win = std::chrono::steady_clock::now();
        const auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration<double>(now - pnp_win).count() >= 1.0 &&
            !detect_input.nn_rune_infos.empty())
        {
            pnp_win = now;
            const transform_tools::TF cam_from_car =
                detect_input.tf_tree.calculate_relative_TF(camera_frame, car_frame);
            const Eigen::Matrix3d Rc = cam_from_car.get_rotation();
            const Eigen::Vector3d tc = cam_from_car.get_offset() * 0.001;
            auto proj_px = [&](const Eigen::Vector3d &pw) -> cv::Point2d {
                const Eigen::Vector3d pc = Rc * pw + tc;
                if (pc.z() <= 1e-6) return {-1.0, -1.0};
                std::vector<cv::Point3d> obj{{pc.x(), pc.y(), pc.z()}};
                std::vector<cv::Point2d> img;
                cv::projectPoints(obj, cv::Vec3d::all(0.0), cv::Vec3d::all(0.0), CAM, DIS, img);
                return img.empty() ? cv::Point2d(-1.0, -1.0) : img.front();
            };
            const cv::Point2d r_pnp = proj_px(target.rune_center);
            const cv::Point2d a_pnp = proj_px(target.armor_module_center);
            double best_da = 1e9;
            cv::Point2d best_nn_a(0.0, 0.0), best_nn_r(0.0, 0.0);
            for (const auto &inf : detect_input.nn_rune_infos)
            {
                const cv::Point2d nn_a(
                    0.25 * (inf.top.x + inf.left.x + inf.right.x + inf.bottom.x),
                    0.25 * (inf.top.y + inf.left.y + inf.right.y + inf.bottom.y));
                const double da = cv::norm(a_pnp - nn_a);
                if (da < best_da)
                {
                    best_da = da;
                    best_nn_a = nn_a;
                    best_nn_r = cv::Point2d(inf.point_R.x, inf.point_R.y);
                }
            }
            const double dr = cv::norm(r_pnp - best_nn_r);
            LOG(INFO) << std::fixed << std::setprecision(1)
                      << "[PNP_CHK] locked=" << target.vapf_plane_locked
                      << " phase=" << std::setprecision(3) << target.phase
                      << std::setprecision(1)
                      << " R_pnp=(" << r_pnp.x << "," << r_pnp.y << ")"
                      << " R_nn=(" << best_nn_r.x << "," << best_nn_r.y << ")"
                      << " dR=" << dr << "px"
                      << " A_pnp=(" << a_pnp.x << "," << a_pnp.y << ")"
                      << " A_nn=(" << best_nn_a.x << "," << best_nn_a.y << ")"
                      << " dA=" << best_da << "px"
                      << " R_car=(" << std::setprecision(2)
                      << target.rune_center.x() << "," << target.rune_center.y() << ","
                      << target.rune_center.z() << ")m";
        }
    }

    std::vector<RuneTarget> rune_targets;
    rune_targets.push_back(std::move(target));

    m_rune_decision_module.set_projection_context(detect_input.tf_tree);
    m_rune_decision_module.update_decision_module(std::move(rune_targets));
    ++m_gate_stats.decision;
}

void PowerRuneProcessor::flush_gate_stats()
{
    GateStats &stats = m_gate_stats;
    const std::int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    if (stats.last_log_ms == 0)
    {
        stats.last_log_ms = now_ms;
        return;
    }
    const std::int64_t elapsed_ms = now_ms - stats.last_log_ms;
    if (elapsed_ms < 1000)
        return;

    LOG(INFO) << "[RuneGate] frames=" << stats.frames * 1000 / elapsed_ms
              << "/s nn_empty=" << stats.nn_empty
              << " view_empty=" << stats.view_empty
              << " blade_empty=" << stats.blade_empty
              << " blades=" << stats.blades
              << " inactive_usable=" << stats.inactive_usable
              << " inactive_unusable=" << stats.inactive_unusable
              << " unusable_armor=" << stats.unusable_armor
              << " unusable_light_arm=" << stats.unusable_light_arm
              << " unusable_R=" << stats.unusable_R
              << " la_missing=" << stats.la_missing
              << " la_solidity=" << stats.la_solidity
              << " la_aspect=" << stats.la_aspect
              << " la_vert_low=" << stats.la_vert_low
              << " la_vert_high=" << stats.la_vert_high
              << " la_border=" << stats.la_border
              << " activated=" << stats.activated
              << " plane_invalid=" << stats.plane_invalid
              << " pieces_empty=" << stats.pieces_empty
              << " pieces_multi=" << stats.pieces_multi
              << " pieces_ok=" << stats.pieces_ok
              << " filter_none=" << stats.filter_none
              << " decision=" << stats.decision;

    stats = GateStats{};
    stats.last_log_ms = now_ms;
}

void PowerRuneProcessor::process_power_rune(const power_rune::RuneInput &detect_input)
{
    PnpCenterPublisher pnp_centers;
    // 所有提前返回路径都要参与计数，离开本函数时结算一次。
    struct GateFlushGuard
    {
        PowerRuneProcessor *self;
        ~GateFlushGuard() { self->flush_gate_stats(); }
    } gate_flush{this};

    // 调参台视频流改为二值化结果，无法生成时回退到原图
    cv::Mat binary_mask;
    struct RuneVizPublisher
    {
        const cv::Mat &raw;
        const cv::Mat &binary;
        ~RuneVizPublisher()
        {
            const cv::Mat &image = binary.empty() ? raw : binary;
            if (!image.empty())
                ImgViz::enqueue_image_zero_copy("Rune/Raw", image);
        }
    } viz_publisher{detect_input.ori_mat, binary_mask};

    ++m_gate_stats.frames;

    if ((int)J_POWER_RUNE.config_["debug"]["POWER_RUNE_DEBUG"])
    {
        J_POWER_RUNE.updateJson();
    }

    //流程：
    //1. 对网络结果进行处理
    //2. 获取外轮廓
    //3. 更新符平面
    //4. 估计相位和运动方程
    //5. 更新火控模块
    
    //检查网络结果是否为空
    if (detect_input.nn_rune_infos.empty())
    {
        //没有网络结果，直接返回
        ++m_gate_stats.nn_empty;
        return;
    }

    // 默认走融合链路：关闭传统视觉二值化/轮廓提取，直接用神经网络 5 关键点驱动 V-APF 平面锁 + MAP 相位预测
    if (m_use_vapf_fused)
    {
        process_vapf_fused(detect_input, pnp_centers.json);
        return;
    }

    //构造符的观测数据
    RuneObservation rune_observation = convert2rune_observation(detect_input);

    if (rune_observation.rune_infos.empty())
    {
        //没有观测结果，直接返回
        ++m_gate_stats.view_empty;
        return;
    }
    
#pragma region 
    if ((int)J_POWER_RUNE.config_["debug"]["POWER_RUNE_DEBUG"] &&
        (int)J_POWER_RUNE.config_["debug"]["POWER_RUNE_DEBUG_DETECT"] &&
        (int)J_POWER_RUNE.config_["debug"]["POWER_RUNE_DEBUG_DETECT_SHOW_NN_IMG"])
    {
        // 网络结果可视化
        cv::Mat ori_img0 = detect_input.ori_mat.clone();
        for (const auto &rune_info : rune_observation.rune_infos)
        {
            cv::rectangle(ori_img0, rune_info.view_rect, cv::Scalar(0, 255, 0), 1);
            cv::circle(ori_img0, rune_info.top, 3, cv::Scalar(0, 255, 0), 2);
            cv::circle(ori_img0, rune_info.left, 3, cv::Scalar(0, 255, 0), 2);
            cv::circle(ori_img0, rune_info.bottom, 3, cv::Scalar(0, 255, 0), 2);
            cv::circle(ori_img0, rune_info.right, 3, cv::Scalar(0, 255, 0), 2);
            cv::circle(ori_img0, rune_info.point_R, 3, cv::Scalar(0, 255, 0), 2);

            std::string cls_text;
            cv::Scalar cls_color;

            if (rune_info.class_id == 0)
            {
                cls_text = "UNHIT";
                cls_color = cv::Scalar(0, 255, 255); // 黄
            }
            else
            {
                cls_text = "HIT";
                cls_color = cv::Scalar(0, 0, 255); // 红
            }

            cv::Point text_pos(
                rune_info.view_rect.x,
                rune_info.view_rect.y - 5 // 框上方
            );

            cv::putText(
                ori_img0,
                cls_text,
                text_pos,
                cv::FONT_HERSHEY_SIMPLEX,
                0.5,
                cls_color,
                1);
        }
        ImgViz::enqueue_image_zero_copy("PowerRune/NNResult", ori_img0);
    }
#pragma endregion

    //获取符号轮廓和语义信息
    RefinedRuneObservation refined_rune_observation = m_rune_observation_refiner.refine(rune_observation);//开销在release下大该0.3ms
    binary_mask = refined_rune_observation.binary_mask;

    //统计每片符叶在 construct_blade 之后是否具备投影准入条件
    for (const auto &single_rune_blade_2D : refined_rune_observation.rune_blade_2D)
    {
        ++m_gate_stats.blades;
        const bool is_inactive = single_rune_blade_2D.rune_state == RuneState::BigInactive
                              || single_rune_blade_2D.rune_state == RuneState::SmallInactive;
        if (!is_inactive)
        {
            ++m_gate_stats.activated;
            continue;
        }
        if (Projector::is_valid_for_projection(single_rune_blade_2D))
        {
            ++m_gate_stats.inactive_usable;
            continue;
        }

        ++m_gate_stats.inactive_unusable;
        if (!single_rune_blade_2D.is_armor_module_usable)
            ++m_gate_stats.unusable_armor;
        if (!single_rune_blade_2D.is_light_arm_usable)
        {
            ++m_gate_stats.unusable_light_arm;
            if (single_rune_blade_2D.light_arm_missing)
                ++m_gate_stats.la_missing;
            if (single_rune_blade_2D.light_arm_solidity_low)
                ++m_gate_stats.la_solidity;
            if (single_rune_blade_2D.light_arm_aspect_ratio_bad)
                ++m_gate_stats.la_aspect;
            if (single_rune_blade_2D.light_arm_vertices_low)
                ++m_gate_stats.la_vert_low;
            if (single_rune_blade_2D.light_arm_vertices_high)
                ++m_gate_stats.la_vert_high;
            if (single_rune_blade_2D.light_arm_near_border)
                ++m_gate_stats.la_border;
        }
        if (!single_rune_blade_2D.is_center_R_usable)
            ++m_gate_stats.unusable_R;
    }

#pragma region 
    if ((int)J_POWER_RUNE.config_["debug"]["POWER_RUNE_DEBUG"] &&
        (int)J_POWER_RUNE.config_["debug"]["POWER_RUNE_DEBUG_DETECT"] &&
        (int)J_POWER_RUNE.config_["debug"]["POWER_RUNE_DEBUG_DETECT_SHOW_SINGLE_BLADE_IMG"])
    {
        //轮廓可视化
        cv::Mat ori_img = rune_observation.ori_img.clone();
        for (const auto &single_rune_blade_2D : refined_rune_observation.rune_blade_2D)
        {
            // ======== 装甲板模块 ========
            if (single_rune_blade_2D.constrained_contours.armor_module_opt.has_value())
            {
                cv::Scalar color = single_rune_blade_2D.is_armor_module_usable
                                       ? cv::Scalar(0, 255, 0)   // 亮绿
                                       : cv::Scalar(80, 80, 80); // 灰

                std::vector<std::vector<cv::Point>> contours;
                contours.push_back(single_rune_blade_2D.constrained_contours.armor_module_opt.value());

                cv::drawContours(ori_img, contours, -1, color, 2);

                cv::putText(
                    ori_img,
                    single_rune_blade_2D.is_armor_module_usable ? "Armor" : "Armor (X)",
                    single_rune_blade_2D.constrained_contours.armor_module_opt.value()[0],
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1);
            }

            // ======== 灯臂 ========
            if (single_rune_blade_2D.constrained_contours.light_arm_opt.has_value())
            {
                cv::Scalar color = single_rune_blade_2D.is_light_arm_usable
                                       ? cv::Scalar(0, 255, 0) // 黄
                                       : cv::Scalar(80, 80, 80); // 灰

                std::vector<std::vector<cv::Point>> contours;
                contours.push_back(single_rune_blade_2D.constrained_contours.light_arm_opt.value());

                cv::drawContours(ori_img, contours, -1, color, 2);

                cv::putText(
                    ori_img,
                    single_rune_blade_2D.is_light_arm_usable ? "LightArm" : "LightArm (X)",
                    single_rune_blade_2D.constrained_contours.light_arm_opt.value()[0],
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1);
            }

            // ======== 中心 R ========
            if (single_rune_blade_2D.constrained_contours.center_R_opt.has_value())
            {
                cv::Scalar color = single_rune_blade_2D.is_center_R_usable
                                       ? cv::Scalar(0, 255, 0) // 白
                                       : cv::Scalar(80, 80, 80);   // 灰

                std::vector<std::vector<cv::Point>> contours;
                contours.push_back(single_rune_blade_2D.constrained_contours.center_R_opt.value());

                cv::drawContours(ori_img, contours, -1, color, 2);

                cv::putText(
                    ori_img,
                    single_rune_blade_2D.is_center_R_usable ? "CenterR" : "CenterR (X)",
                    single_rune_blade_2D.constrained_contours.center_R_opt.value()[0],
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1);
            }

            // ======== Rune 状态（直接贴在装甲板轮廓第一个点附近） ========
            if (single_rune_blade_2D.constrained_contours.armor_module_opt.has_value())
            {
                std::string state_text;
                switch (single_rune_blade_2D.rune_state)
                {
                case RuneState::BigInactive:
                    state_text = "Big-I";
                    break;
                case RuneState::BigActivated:
                    state_text = "Big-A";
                    break;
                case RuneState::SmallInactive:
                    state_text = "Small-I";
                    break;
                case RuneState::SmallActivated:
                    state_text = "Small-A";
                    break;
                }

                cv::putText(
                    ori_img,
                    state_text,
                    single_rune_blade_2D.constrained_contours.armor_module_opt.value()[0] + cv::Point(5, 15),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.6,
                    cv::Scalar(255, 255, 255),
                    2);
            }
        }
        ImgViz::enqueue_image_zero_copy("PowerRune/Contours", ori_img);
    }
#pragma endregion

    if(refined_rune_observation.rune_blade_2D.empty())
    {
        //没有传统识别结果,直接返回
        ++m_gate_stats.blade_empty;
        return;
    }

#pragma region 
    //符平面
    if ((int)J_POWER_RUNE.config_["debug"]["POWER_RUNE_DEBUG"] &&
        (int)J_POWER_RUNE.config_["debug"]["POWER_RUNE_DEBUG_REBUILD"] &&
        (int)J_POWER_RUNE.config_["debug"]["POWER_RUNE_DEBUG_REBUILD_REPROJECT_IMG"])
    {
        m_power_rune_plane.set_debug_rune_targets(m_debug_rune_targets);
    }
#pragma endregion
    
    //更新符平面
    m_power_rune_plane.update_power_rune_plane(refined_rune_observation);    
    InactiveTargets inactive_targets = m_power_rune_plane.get_inactive_targets();
    inactive_targets.is_big_rune = rune_observation.is_big_rune;

    //没有结果直接返回
    if (!inactive_targets.is_vaild)
    {
        ++m_gate_stats.plane_invalid;
        return;
    }

    //与相位估计器的准入条件保持一致：大符最多 2 片，小符只接受 1 片。
    const std::size_t piece_limit = rune_observation.is_big_rune ? 2 : 1;
    const std::size_t piece_count = inactive_targets.rune_pieces.size();
    if (piece_count == 0)
        ++m_gate_stats.pieces_empty;
    else if (piece_count > piece_limit)
        ++m_gate_stats.pieces_multi;
    else
        ++m_gate_stats.pieces_ok;
    const bool pieces_acceptable = piece_count > 0 && piece_count <= piece_limit;

    pnp_centers.json = pnp_centers_json(inactive_targets, refined_rune_observation.tf_tree);
    
    //估计相位和运动方程
    m_phase_motion_estimator.estimate_phase_motion(inactive_targets);
    std::optional<std::vector<RuneTarget>> rune_targets_opt = m_phase_motion_estimator.try_get_rune_targets();
    
    //没有结果直接跳过
    if (!rune_targets_opt.has_value())
    {
        //片数不合格的已单独计数，这里只统计滤波侧（方向未定/候选不足）的拒帧。
        if (pieces_acceptable)
            ++m_gate_stats.filter_none;
        return;
    }
    
    //运行到此处说明有滤波后的数据
    std::vector<RuneTarget> rune_targets = std::move(rune_targets_opt.value());

#pragma region 
    if ((int)J_POWER_RUNE.config_["debug"]["POWER_RUNE_DEBUG"] &&
        (int)J_POWER_RUNE.config_["debug"]["POWER_RUNE_DEBUG_REBUILD"] &&
        (int)J_POWER_RUNE.config_["debug"]["POWER_RUNE_DEBUG_REBUILD_REPROJECT_IMG"])
    {
        m_debug_rune_targets = rune_targets;
    }
#pragma endregion

    m_rune_decision_module.set_projection_context(refined_rune_observation.tf_tree);
    m_rune_decision_module.update_decision_module(std::move(rune_targets));
    ++m_gate_stats.decision;

}

RuneObservation PowerRuneProcessor::convert2rune_observation(const power_rune::RuneInput &detect_input)
{
    RuneObservation rune_observation;
    rune_observation.is_big_rune = detect_input.is_big_rune;
    rune_observation.ori_img = detect_input.ori_mat;
    rune_observation.tf_tree = detect_input.tf_tree;

    rune_observation.timestamp = PRF::timestamp_to_foxglove_time(detect_input.timestamp);
    
    rune_observation.rune_infos.reserve(detect_input.nn_rune_infos.size());
    for (const auto &NN_rune_info : detect_input.nn_rune_infos)
    {
        // 关键点集
        std::vector<cv::Point2i> points;
        points.reserve(5);
        points.push_back(NN_rune_info.top);
        points.push_back(NN_rune_info.left);
        points.push_back(NN_rune_info.point_R);
        points.push_back(NN_rune_info.right);
        points.push_back(NN_rune_info.bottom);


        // 拟合椭圆，扩展长短边
        cv::RotatedRect rotated_rect = cv::minAreaRect(points);
        rotated_rect.size = rotated_rect.size * (float)J_POWER_RUNE.config_["detect"]["extand_rotated_rect"];

        // 视图
        cv::Rect view_rect = rotated_rect.boundingRect();
        view_rect &= cv::Rect(0, 0, detect_input.ori_mat.cols, detect_input.ori_mat.rows);
        if (view_rect.empty())
        {
            LOG(ERROR)<<"[convert2rune_observation]错误的view_rect";
            continue;
        }

        // 赋值
        RuneInfo rune_info;
        rune_info.top = NN_rune_info.top;
        rune_info.left = NN_rune_info.left;
        rune_info.bottom = NN_rune_info.bottom;
        rune_info.right = NN_rune_info.right;
        rune_info.point_R = NN_rune_info.point_R;
        rune_info.class_id = NN_rune_info.class_id;
        rune_info.rotated_rect = rotated_rect;
        rune_info.view_rect = view_rect;
        rune_info.view = detect_input.ori_mat(view_rect).clone();
        rune_info.color = detect_input.cd_my_color == 0 ? rune_info.RED : rune_info.BLUE;
        rune_observation.rune_infos.emplace_back(std::move(rune_info));
    }

    return rune_observation;
}
