#include "VapfWheelSlotTracker.hpp"

#include "PnPVariable.hpp"
#include "common/power_rune_function.hpp"
#include "json.hpp"
#include "vapf_arm_centerline.hpp"

#include <glog/logging.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <vector>

VapfWheelSlotTracker::VapfWheelSlotTracker()
    : m_plane_lock(m_geom_cfg),
      m_predictor(vapf_rune::RuneMode::Large)
{
}

void VapfWheelSlotTracker::configure(const vapf_rune::RuneGeometryConfig &geom_cfg)
{
    m_geom_cfg = geom_cfg;
    m_geom_cfg.enable_arm_line_constraint = true;
    if (m_geom_cfg.center_ray_sigma_m <= 0.0)
    {
        m_geom_cfg.center_ray_sigma_m = 0.015;
    }
    m_plane_lock = vapf_rune::AnisotropicUprightPlaneLock(m_geom_cfg);
    reset_all();
}

void VapfWheelSlotTracker::reset_all()
{
    m_plane_lock.reset();
    m_predictor.reset();
    reset_slots();
    m_plane_locked = false;
    m_last_wheel_t = -1e9;
    m_has_obs_start = false;
}

void VapfWheelSlotTracker::reset_slots()
{
    m_slots = {};
    m_locked_slot = -1;
    m_last_switch_t = -1e9;
    m_has_locked_obs = false;
    m_last_locked_theta = 0.0;
    m_last_locked_t = -1e9;
}

void VapfWheelSlotTracker::notify_shot_fired(double t_fire_sec, double flight_time_s, double p_hit_at_fire)
{
    std::lock_guard<std::mutex> lock(m_fire_mutex);
    m_has_pending_fire = true;
    m_pending_fire_t = t_fire_sec;
    m_pending_flight_s = std::clamp(flight_time_s, 0.10, 0.80);
    m_pending_p_hit = p_hit_at_fire;
}

void VapfWheelSlotTracker::consume_pending_fire_events(double current_t_sec)
{
    bool has_ev = false;
    double fire_t = current_t_sec;
    double flight_s = 0.27;
    {
        std::lock_guard<std::mutex> lock(m_fire_mutex);
        if (m_has_pending_fire)
        {
            has_ev = true;
            fire_t = m_pending_fire_t;
            flight_s = m_pending_flight_s;
            m_has_pending_fire = false;
        }
    }
    bool enable_in_flight = true;
    const cv::FileNode in_flight_node = J_POWER_RUNE.config_["vapf_fused"]["enable_in_flight_switch"];
    if (!in_flight_node.empty())
    {
        enable_in_flight = static_cast<int>(in_flight_node) != 0;
    }
    if (enable_in_flight && has_ev && m_locked_slot >= 0 && m_locked_slot < 5)
    {
        const double ref_t = (std::abs(fire_t - current_t_sec) <= 1.0) ? fire_t : current_t_sec;
        m_slots[m_locked_slot].in_flight_until_t = ref_t + flight_s + 0.15;
    }
}

int VapfWheelSlotTracker::select_best_available_slot(double t_sec, int direction) const
{
    std::vector<int> avail;
    avail.reserve(5);
    for (int k = 0; k < 5; ++k)
    {
        if (m_slots[k].is_lit && t_sec >= m_slots[k].in_flight_until_t)
        {
            avail.push_back(k);
        }
    }
    if (avail.empty())
    {
        return -1;
    }
    if (avail.size() == 1)
    {
        return avail[0];
    }

    int best = avail[0];
    for (std::size_t i = 1; i < avail.size(); ++i)
    {
        const int cand = avail[i];
        const double d_phase =
            std::remainder((cand - best) * vapf_rune::kStep72, 2.0 * vapf_rune::kPi);
        if ((direction >= 0 && d_phase > 0.0) || (direction < 0 && d_phase < 0.0))
        {
            best = cand;
        }
    }
    return best;
}

std::optional<RuneTarget> VapfWheelSlotTracker::process(const power_rune::RuneInput &detect_input)
{
    const double t_sec =
        std::chrono::duration<double>(detect_input.timestamp.time_since_epoch()).count();

    if (m_is_big_rune != detect_input.is_big_rune)
    {
        m_is_big_rune = detect_input.is_big_rune;
        m_predictor.setMode(m_is_big_rune ? vapf_rune::RuneMode::Large : vapf_rune::RuneMode::Small);
        reset_slots();
        m_has_obs_start = false;
    }
    if (m_last_wheel_t > 0.0 && (t_sec - m_last_wheel_t) > 1.5)
    {
        reset_slots();
    }

    if (detect_input.nn_rune_infos.empty())
    {
        return std::nullopt;
    }

    if (!m_has_obs_start)
    {
        m_has_obs_start = true;
        m_obs_start_t = t_sec;
        m_last_obs_t = t_sec;
    }
    else
    {
        const double gap_s = t_sec - m_last_obs_t;
        if (gap_s > 30.0 || gap_s < -1.0)
        {
            m_obs_start_t = t_sec;
        }
        m_last_obs_t = t_sec;
    }

    // nx-rune: car_frame 与 gimbal_frame 均为 FLU，平移单位为 mm（*0.001 转米）
    const transform_tools::TF car_from_camera =
        detect_input.tf_tree.calculate_absolute_TF(camera_frame);
    const Eigen::Vector3d cam_p_car_flu = car_from_camera.get_offset() * 0.001;
    const Eigen::Matrix3d R_car_flu_from_cam_flu =
        car_from_camera.get_rotation() * vapf_rune::fluToRdfMatrix();

    const bool has_distortion =
        std::abs(DIS(0, 0)) > 1e-9 || std::abs(DIS(0, 1)) > 1e-9 ||
        std::abs(DIS(0, 2)) > 1e-9 || std::abs(DIS(0, 3)) > 1e-9 ||
        std::abs(DIS(0, 4)) > 1e-9;
    const cv::Vec<double, 5> zero_dist(0.0, 0.0, 0.0, 0.0, 0.0);

    auto undistort_pt = [&](const cv::Point2d &p) -> cv::Point2d {
        if (!has_distortion)
        {
            return p;
        }
        std::vector<cv::Point2d> in{p}, out;
        cv::undistortPoints(in, out, CAM, DIS, cv::noArray(), CAM);
        return out.empty() ? p : out[0];
    };

    // 1) 构造检测列表（保留原始像素用于灯臂提取，去畸变像素用于 3D 解算）
    struct PendingDetWithRaw
    {
        vapf_rune::RuneDetection2D det;
        std::array<cv::Point2d, 5> raw_kpts{};
    };
    std::vector<PendingDetWithRaw> pending_list;
    std::vector<vapf_rune::RuneDetection2D> activated_dets;
    pending_list.reserve(detect_input.nn_rune_infos.size());
    activated_dets.reserve(detect_input.nn_rune_infos.size());

    for (const auto &info : detect_input.nn_rune_infos)
    {
        std::vector<cv::Point2d> raw_kpts(5);
        if (info.has_float_keypoints)
        {
            for (int k = 0; k < 5; ++k)
                raw_kpts[k] = cv::Point2d(info.keypoints_f[k].x, info.keypoints_f[k].y);
        }
        else
        {
            raw_kpts[0] = cv::Point2d(info.top.x, info.top.y);
            raw_kpts[1] = cv::Point2d(info.left.x, info.left.y);
            raw_kpts[2] = cv::Point2d(info.point_R.x, info.point_R.y);
            raw_kpts[3] = cv::Point2d(info.right.x, info.right.y);
            raw_kpts[4] = cv::Point2d(info.bottom.x, info.bottom.y);
        }

        std::vector<cv::Point2d> undist_kpts = raw_kpts;
        if (has_distortion)
        {
            cv::undistortPoints(raw_kpts, undist_kpts, CAM, DIS, cv::noArray(), CAM);
        }

        vapf_rune::RuneDetection2D d;
        d.class_id = info.class_id;
        d.confidence = static_cast<double>(info.confidence);
        for (int k = 0; k < 5; ++k)
        {
            d.kpts[k] = undist_kpts[k];
            d.kpt_confs[k] = static_cast<double>(info.keypoint_confidences[k]);
        }

        if (info.class_id == 0)
        {
            PendingDetWithRaw item;
            item.det = d;
            for (int k = 0; k < 5; ++k)
                item.raw_kpts[k] = raw_kpts[k];
            pending_list.push_back(std::move(item));
        }
        else
        {
            activated_dets.push_back(d);
        }
    }

    std::sort(pending_list.begin(), pending_list.end(),
              [](const PendingDetWithRaw &a, const PendingDetWithRaw &b) {
                  return a.det.confidence > b.det.confidence;
              });
    std::sort(activated_dets.begin(), activated_dets.end(),
              [](const vapf_rune::RuneDetection2D &a, const vapf_rune::RuneDetection2D &b) {
                  return a.confidence > b.confidence;
              });

    // 1.5) 严格仅对未激活扇叶（class_id == 0，独有细长灯臂）提取方案4两迭代中轴线
    std::vector<vapf_rune::ArmCenterlineResult> frame_arm_lines_undist;
    frame_arm_lines_undist.reserve(pending_list.size());
    cv::Point2d r_ref_undist(0.0, 0.0);
    double ring_diam_ref = 0.0;
    bool has_r_ref = false;
    const bool is_blue = (detect_input.cd_my_color == 1);

    if (!detect_input.ori_mat.empty() && detect_input.ori_mat.type() == CV_8UC3)
    {
        for (auto &item : pending_list)
        {
            const auto arm_res =
                vapf_rune::extractArmCenterline2Iter(detect_input.ori_mat, item.raw_kpts, is_blue);
            if (arm_res.valid)
            {
                const cv::Point2d u_p1 = undistort_pt(arm_res.p1);
                const cv::Point2d u_p2 = undistort_pt(arm_res.p2);
                item.det.has_arm_line = true;
                item.det.arm_p1 = u_p1;
                item.det.arm_p2 = u_p2;
                item.det.arm_line_weight = 1.0;

                vapf_rune::ArmCenterlineResult u_res = arm_res;
                u_res.p1 = u_p1;
                u_res.p2 = u_p2;
                const cv::Point2d lv = u_p2 - u_p1;
                const double ln = std::hypot(lv.x, lv.y);
                if (ln > 1e-4)
                {
                    u_res.dir = cv::Point2d(lv.x / ln, lv.y / ln);
                    frame_arm_lines_undist.push_back(u_res);
                }
            }
            if (!has_r_ref && item.det.kpt_confs[2] >= 0.25)
            {
                r_ref_undist = item.det.kpts[2];
                ring_diam_ref = 0.5 * (
                    std::hypot(item.det.kpts[0].x - item.det.kpts[4].x, item.det.kpts[0].y - item.det.kpts[4].y) +
                    std::hypot(item.det.kpts[1].x - item.det.kpts[3].x, item.det.kpts[1].y - item.det.kpts[3].y));
                has_r_ref = true;
            }
        }
    }

    std::optional<std::pair<cv::Point2d, double>> intersected_center_px;
    if (has_r_ref && frame_arm_lines_undist.size() >= 2)
    {
        const auto ci_res =
            vapf_rune::intersectArmCenterlines2D(frame_arm_lines_undist, r_ref_undist, ring_diam_ref);
        if (ci_res.valid)
        {
            intersected_center_px = std::make_pair(ci_res.center_px, ci_res.sin_span);
            m_plane_lock.addCenterRayObservation(
                ci_res.center_px, ci_res.sin_span, CAM, zero_dist,
                cam_p_car_flu, R_car_flu_from_cam_flu);
        }
    }

    // 2) 更新 V-APF 竖直平面锁（仅用高置信且含可靠 R 标或共面第9点的检测更新）
    constexpr double kHighConfThr = 0.25;
    int plane_updated = 0;
    for (const auto &item : pending_list)
    {
        const auto &d = item.det;
        if (d.confidence >= kHighConfThr && (d.kpt_confs[2] >= 0.25 || intersected_center_px.has_value()))
        {
            vapf_rune::RuneDetection2D d_use = d;
            if (intersected_center_px.has_value() && std::abs(m_geom_cfg.z_r_offset_m) < 1e-6)
            {
                d_use.kpts[2] = intersected_center_px->first;
            }
            m_plane_lock.update(d_use, CAM, zero_dist, cam_p_car_flu, R_car_flu_from_cam_flu,
                                /*use_prev_pose_hint=*/(plane_updated == 0));
            if (++plane_updated >= 2)
                break;
        }
    }
    if (plane_updated == 0)
    {
        for (const auto &d : activated_dets)
        {
            if (d.confidence >= kHighConfThr && d.kpt_confs[2] >= 0.25)
            {
                m_plane_lock.update(d, CAM, zero_dist, cam_p_car_flu, R_car_flu_from_cam_flu,
                                    /*use_prev_pose_hint=*/true);
                break;
            }
        }
    }

    if (!m_plane_lock.isInitialized())
    {
        return std::nullopt;
    }
    m_plane_locked = (m_plane_lock.updateCount() >= 8);

    // 预计算当前时刻的轮盘理论相位（用于低置信候选的 3D 槽位先验投影门控召回）
    bool has_prior_wheel = false;
    double prior_theta_ref = 0.0;
    if (m_predictor.sampleCount() >= 3)
    {
        const vapf_rune::PhasePrediction p_prior = m_predictor.predict(t_sec, 0.0);
        if (p_prior.valid)
        {
            has_prior_wheel = true;
            prior_theta_ref = p_prior.theta_now_smooth;
        }
    }
    auto passes_low_conf_slot_prior = [&](double theta) -> bool {
        if (!has_prior_wheel)
            return false;
        for (int k = 0; k < 5; ++k)
        {
            const double slot_th = prior_theta_ref + k * vapf_rune::kStep72;
            if (std::abs(std::remainder(theta - slot_th, 2.0 * vapf_rune::kPi)) <= 0.28)
                return true;
        }
        return false;
    };

    // 3) 轮盘运动层：全可见叶统一 mod 72° 逆方差融合
    struct ObsBlade
    {
        double theta = 0.0;
        double sigma = 0.015;
        double conf = 0.9;
        bool is_pending = true;
    };
    std::vector<ObsBlade> obs_blades;
    obs_blades.reserve(pending_list.size() + activated_dets.size());

    for (const auto &item : pending_list)
    {
        const auto &d = item.det;
        const auto ang = m_plane_lock.extractBladeAngle(d, CAM, cam_p_car_flu, R_car_flu_from_cam_flu, zero_dist);
        if (!ang.has_value())
            continue;
        if (d.confidence < kHighConfThr && !passes_low_conf_slot_prior(ang->first))
            continue;
        const double sig_use = (d.confidence < kHighConfThr) ? (ang->second * 1.6) : ang->second;
        obs_blades.push_back(ObsBlade{ang->first, sig_use, d.confidence, true});
        m_predictor.addObservation(t_sec, ang->first, sig_use);
    }
    for (const auto &d : activated_dets)
    {
        const auto ang = m_plane_lock.extractBladeAngle(d, CAM, cam_p_car_flu, R_car_flu_from_cam_flu, zero_dist);
        if (!ang.has_value())
            continue;
        if (d.confidence < kHighConfThr && !passes_low_conf_slot_prior(ang->first))
            continue;
        const double sig_use = (d.confidence < kHighConfThr) ? (ang->second * 2.0) : (ang->second * 1.5);
        obs_blades.push_back(ObsBlade{ang->first, sig_use, d.confidence, false});
        m_predictor.addObservation(t_sec, ang->first, sig_use);
    }

    if (obs_blades.empty())
    {
        return std::nullopt;
    }
    m_last_wheel_t = t_sec;

    const int n_samples = m_predictor.sampleCount();
    const double t_span = (n_samples > 0) ? (t_sec - m_predictor.t0()) : 0.0;
    const bool motion_ready = m_is_big_rune ? (n_samples >= 6 && t_span >= 0.25) : (n_samples >= 5);
    if (!motion_ready)
    {
        return std::nullopt;
    }

    const vapf_rune::PhasePrediction pred_now = m_predictor.predict(t_sec, 0.0);
    const vapf_rune::PhasePrediction pred_lead = m_predictor.predict(t_sec, 0.35);
    if (!pred_now.valid || !pred_lead.valid)
    {
        return std::nullopt;
    }

    // 4) 5 槽位目标状态机
    const double theta_ref = pred_now.theta_now_smooth;
    std::array<bool, 5> seen_lit{};
    std::array<bool, 5> seen_act{};
    std::array<double, 5> slot_conf{};
    std::array<bool, 5> slot_has_obs{};
    std::array<double, 5> slot_obs_w{};
    std::array<double, 5> slot_obs_theta{};

    for (const auto &ob : obs_blades)
    {
        int best_k = -1;
        double best_err = std::numeric_limits<double>::max();
        for (int k = 0; k < 5; ++k)
        {
            const double slot_th = theta_ref + k * vapf_rune::kStep72;
            const double err = std::abs(std::remainder(ob.theta - slot_th, 2.0 * vapf_rune::kPi));
            if (err < best_err)
            {
                best_err = err;
                best_k = k;
            }
        }
        if (best_k >= 0 && best_err <= 0.45)
        {
            if (ob.is_pending)
            {
                seen_lit[best_k] = true;
                slot_conf[best_k] = std::max(slot_conf[best_k], ob.conf);
                const double w_ob = 1.0 / std::max(ob.sigma * ob.sigma, 1e-6);
                const double ref_th = theta_ref + best_k * vapf_rune::kStep72;
                const double unwrapped_th =
                    ref_th + std::remainder(ob.theta - ref_th, 2.0 * vapf_rune::kPi);
                if (!slot_has_obs[best_k])
                {
                    slot_obs_theta[best_k] = unwrapped_th;
                    slot_obs_w[best_k] = w_ob;
                    slot_has_obs[best_k] = true;
                }
                else
                {
                    const double w_tot = slot_obs_w[best_k] + w_ob;
                    slot_obs_theta[best_k] =
                        (slot_obs_w[best_k] * slot_obs_theta[best_k] + w_ob * unwrapped_th) / w_tot;
                    slot_obs_w[best_k] = w_tot;
                }
            }
            else
            {
                seen_act[best_k] = true;
            }
        }
    }

    // 与帧率无关的时间消抖参数（避免高帧率 174fps 下几帧抖动触发乒乓切叶）
    constexpr double kLitConfirmS = 0.030;      // 持续点亮 >= 30ms 才确认可打
    constexpr double kActConfirmS = 0.040;      // 明确看到已激活状态 >= 40ms 快速灭灯切叶
    constexpr double kUnlitTimeoutS = 0.140;    // 仅失检/遮挡时持续 >= 140ms 才判熄灭

    // 切叶最小冷却时间：优先读 vapf_fused.min_switch_cooldown_s，否则跟随对应模式的 fire_cooldown_time
    double min_switch_cooldown_s = m_is_big_rune ? 0.70 : 0.40;
    const cv::FileNode dec_node =
        J_POWER_RUNE.config_[m_is_big_rune ? "big_rune_decision_module" : "small_rune_decision_module"];
    if (!dec_node.empty() && !dec_node["fire_cooldown_time"].empty())
    {
        min_switch_cooldown_s = std::max(0.15, static_cast<double>(dec_node["fire_cooldown_time"]));
    }
    const cv::FileNode vapf_sw_node = J_POWER_RUNE.config_["vapf_fused"]["min_switch_cooldown_s"];
    if (!vapf_sw_node.empty())
    {
        min_switch_cooldown_s = std::max(0.15, static_cast<double>(vapf_sw_node));
    }

    for (int k = 0; k < 5; ++k)
    {
        auto &sl = m_slots[k];
        if (seen_lit[k])
        {
            if (sl.lit_streak == 0)
                sl.first_lit_t = t_sec;
            sl.lit_streak++;
            sl.unlit_streak = 0;
            sl.first_act_t = -1e9;
            sl.last_lit_t = t_sec;
            sl.last_conf = slot_conf[k];
            if (m_locked_slot < 0 || (sl.lit_streak >= 2 && (t_sec - sl.first_lit_t) >= kLitConfirmS))
            {
                sl.is_lit = true;
            }
        }
        else if (seen_act[k])
        {
            if (sl.first_act_t < 0.0)
                sl.first_act_t = t_sec;
            sl.lit_streak = 0;
            sl.first_lit_t = -1e9;
            sl.unlit_streak += 2;
            if (sl.unlit_streak >= 3 && (t_sec - sl.first_act_t) >= kActConfirmS)
            {
                sl.is_lit = false;
            }
        }
        else
        {
            sl.lit_streak = 0;
            sl.first_lit_t = -1e9;
            sl.first_act_t = -1e9;
            sl.unlit_streak++;
            if (sl.unlit_streak >= 4 && (t_sec - sl.last_lit_t) >= kUnlitTimeoutS)
            {
                sl.is_lit = false;
            }
        }
    }

    consume_pending_fire_events(t_sec);

    // 5) 槽位锁定与 InFlight 预切换
    const auto is_slot_available = [&](int k) {
        return k >= 0 && k < 5 && m_slots[k].is_lit && (t_sec >= m_slots[k].in_flight_until_t);
    };

    const int prev_locked_slot = m_locked_slot;
    const bool switch_cooled_down = (prev_locked_slot < 0) ||
                                    ((t_sec - m_last_switch_t) >= min_switch_cooldown_s) ||
                                    ((t_sec - m_slots[prev_locked_slot].last_lit_t) >= 0.250);
    const int best_avail = select_best_available_slot(t_sec, pred_now.direction);
    if (!is_slot_available(m_locked_slot) && switch_cooled_down)
    {
        if (best_avail >= 0)
        {
            m_locked_slot = best_avail;
        }
        else if (m_locked_slot < 0 || !m_slots[m_locked_slot].is_lit)
        {
            int any_lit = -1;
            for (int k = 0; k < 5; ++k)
            {
                if (m_slots[k].is_lit)
                {
                    any_lit = k;
                    break;
                }
            }
            m_locked_slot = any_lit;
        }
    }

    if (m_locked_slot < 0 || !m_slots[m_locked_slot].is_lit)
    {
        return std::nullopt;
    }
    if (prev_locked_slot >= 0 && m_locked_slot != prev_locked_slot)
    {
        LOG(INFO) << std::fixed << std::setprecision(3)
                  << "[SW_SRC][Slot] " << prev_locked_slot << "->" << m_locked_slot
                  << " since_last_sw=" << (t_sec - m_last_switch_t) << "s"
                  << " prev_age=" << (t_sec - m_slots[prev_locked_slot].last_lit_t) << "s"
                  << " prev_lit=" << m_slots[prev_locked_slot].is_lit
                  << " prev_seen=" << seen_lit[prev_locked_slot]
                  << " prev_act=" << seen_act[prev_locked_slot]
                  << " theta_ref=" << theta_ref;
        m_last_switch_t = t_sec;
    }

    // 6) 输出 nx-rune 原生 FLU car_frame 下的 RuneTarget
    // 优先使用本帧锁定槽位的实测角度 ob.theta；
    // 若本帧未匹配到该槽位（短暂遮挡/模型漂移），优先保持上一帧实测角度 m_last_locked_theta，
    // 避免瞬时回退到存在拟合偏差的 model_slot_theta 造成 ±0.48 rad (110px) 抖动。
    const double model_slot_theta = theta_ref + m_locked_slot * vapf_rune::kStep72;
    const bool locked_changed = (prev_locked_slot != m_locked_slot);
    double slot_theta = model_slot_theta;
    if (slot_has_obs[m_locked_slot])
    {
        slot_theta = slot_obs_theta[m_locked_slot];
        m_last_locked_theta = slot_theta;
        m_last_locked_t = t_sec;
        m_has_locked_obs = true;
    }
    else if (!locked_changed && m_has_locked_obs && (t_sec - m_last_locked_t) <= 0.25)
    {
        slot_theta = m_last_locked_theta;
    }
    else
    {
        m_has_locked_obs = false;
    }

    // 1 Hz 预测器误差诊断：对比模型当前角 model_slot_theta 与实测角 slot_theta
    {
        static auto pred_log_t = std::chrono::steady_clock::now();
        const auto pnow = std::chrono::steady_clock::now();
        if (std::chrono::duration<double>(pnow - pred_log_t).count() >= 1.0)
        {
            pred_log_t = pnow;
            const double fit_err = std::remainder(slot_theta - model_slot_theta, 2.0 * vapf_rune::kPi);
            LOG(INFO) << std::fixed << std::setprecision(3)
                      << "[PRED_CHK] n=" << n_samples
                      << " span=" << t_span << "s"
                      << " dir=" << pred_now.direction
                      << " a=" << pred_now.est_a
                      << " b=" << pred_now.est_b
                      << " w=" << pred_now.est_w
                      << " phi=" << pred_now.est_phi
                      << " obs_hit=" << (slot_has_obs[m_locked_slot] ? 1 : 0)
                      << " fit_err=" << fit_err << "rad(" << (fit_err * 180.0 / vapf_rune::kPi) << "deg)";
        }
    }
    const Eigen::Vector3d P_flu = m_plane_lock.planeCenterWorld();
    const Eigen::Vector3d n_flu = m_plane_lock.planeNormalWorld().normalized();
    const vapf_rune::PlaneBasis basis = vapf_rune::makePlaneBasis(n_flu);
    const Eigen::Vector3d rot_axis_flu = basis.right.cross(basis.up).normalized();

    RuneTarget target{};
    target.rune_center = P_flu;
    target.start_vector = basis.right;
    target.rune_plane_world_normal = rot_axis_flu;
    target.phase = slot_theta;
    target.armor_module_center =
        P_flu + m_geom_cfg.r_arm_m * (std::cos(slot_theta) * basis.right + std::sin(slot_theta) * basis.up);
    target.is_big_rune = m_is_big_rune;
    target.capture_timestamp = PRF::timestamp_to_foxglove_time(detect_input.timestamp);

    int lit_count = 0;
    for (int k = 0; k < 5; ++k)
    {
        if (m_slots[k].is_lit)
            ++lit_count;
    }
    target.inactivate_target_num = std::max(1, lit_count);

    const double sign = (pred_now.direction >= 0) ? 1.0 : -1.0;
    if (m_is_big_rune)
    {
        const double a = pred_now.est_a;
        const double w = pred_now.est_w;
        const double phi_now = w * t_span + pred_now.est_phi;
        const double coef_A = -sign * (a / w) * std::cos(phi_now);
        const double coef_B = sign * (a / w) * std::sin(phi_now);
        const double coef_b = sign * pred_now.est_b;
        const double coef_C = slot_theta - coef_A;

        auto &mm = target.big_rune_motion_model;
        mm.reference_timestamp = target.capture_timestamp;
        mm.phase_cos_coefficient = coef_A;
        mm.phase_sin_coefficient = coef_B;
        mm.phase_linear_velocity = coef_b;
        mm.phase_constant_offset_radians = coef_C;
        mm.speed_angular_frequency = w;
        mm.speed_amplitude = a;
        mm.speed_phase_shift = phi_now;
        target.angular_velocity = 0.0;
    }
    else
    {
        target.angular_velocity = sign * (vapf_rune::kPi / 3.0);
    }

    // Idea-5 概率环门控 + 初始观察期 + 槽位 InFlight + 切叶到位保护
    const double dist_est = std::max(1.0, target.armor_module_center.norm());
    const double sig_arc = m_geom_cfg.r_arm_m * pred_lead.sigma_theta_rad;
    const double sig_depth =
        std::sqrt(std::max(m_plane_lock.centerCovWorld().trace() / 3.0, 1e-6));
    const double sig_grav = 0.125 * sig_depth;
    const double sig_spread = dist_est * 0.0015;
    const double sig_tot = std::hypot(sig_arc, std::hypot(sig_grav, sig_spread));
    const double var2 = 2.0 * std::max(sig_tot * sig_tot, 1e-8);

    constexpr double r_outer = 0.150;
    const double p_hit = 1.0 - std::exp(-(r_outer * r_outer) / var2);
    const double p_high = 1.0 - std::exp(-(0.075 * 0.075) / var2);
    double exp_ring = 0.0;
    for (int k = 1; k <= 10; ++k)
    {
        const double rk = k * (r_outer / 10.0);
        exp_ring += 1.0 - std::exp(-(rk * rk) / var2);
    }

    double observe_time_s = 10.0;
    const cv::FileNode obs_node =
        J_POWER_RUNE.config_["big_rune_decision_module"]["vapf_initial_observe_time_s"];
    if (!obs_node.empty())
    {
        observe_time_s = static_cast<double>(obs_node);
    }
    const bool observe_ready = (t_sec - m_obs_start_t) >= observe_time_s;
    const bool slot_not_in_flight = (t_sec >= m_slots[m_locked_slot].in_flight_until_t);
    const bool switch_settled = (t_sec - m_last_switch_t) >= min_switch_cooldown_s;

    target.has_vapf_uncertainty = true;
    target.vapf_plane_locked = m_plane_locked;
    target.vapf_sigma_theta_rad = pred_lead.sigma_theta_rad;
    target.vapf_p_hit = p_hit;
    target.vapf_expected_ring = exp_ring;
    target.vapf_fire_allowed =
        observe_ready && m_plane_locked && slot_not_in_flight && switch_settled &&
        (p_hit >= 0.85) && (p_high >= 0.35);
    target.vapf_direct_slot_switch = true;

    return target;
}
