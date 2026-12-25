#pragma once
/**
 * @file vapf_rune_pipeline.hpp
 * @brief Single-header drop-in facade combining AnisotropicUprightPlaneLock +
 *        VAPFRunePhasePredictor (Small & Large Rune) + Ballistic & Idea-5 Fire Gate.
 *
 * Typical usage (~10 lines behind SZU model-0624.onnx):
 *   vapf_rune::VapfRunePipeline pipe;
 *   pipe.setMode(is_large_rune ? vapf_rune::RuneMode::Large : vapf_rune::RuneMode::Small);
 *   auto out = pipe.step(t_sec, K, dist, cam_p_world, R_wc_flu, detections);
 *   if (out.ballistics.valid) {
 *     sendGimbal(out.ballistics.aim_yaw_world_rad, out.ballistics.aim_pitch_world_rad, out.ballistics.fire_advice);
 *   }
 */

#include <algorithm>
#include <cmath>
#include <vector>

#include "vapf_rune_plane_lock.hpp"
#include "vapf_rune_predictor.hpp"

namespace vapf_rune {

struct VapfRuneOutput {
  bool has_detection = false;
  bool plane_locked = false;
  int blades_fused = 0;
  double active_blade_theta_rad = 0.0;
  Eigen::Vector3d plane_center_world = Eigen::Vector3d::Zero();
  Eigen::Vector3d plane_normal_world = Eigen::Vector3d::Zero();
  BallisticSolution ballistics;
};

class VapfRunePipeline {
 public:
  VapfRunePipeline(
      const RuneGeometryConfig& geom_cfg = {},
      const BallisticConfig& bal_cfg = {},
      RuneMode mode = RuneMode::Large)
      : geom_cfg_(geom_cfg),
        bal_cfg_(bal_cfg),
        plane_lock_(geom_cfg),
        predictor_(mode) {}

  void setMode(RuneMode mode) { predictor_.setMode(mode); }
  RuneMode mode() const { return predictor_.mode(); }

  /// Reset BOTH plane lock and phase predictor (call when robot chassis moves > 0.15m or switches rune side).
  void resetAll() {
    plane_lock_.reset();
    predictor_.reset();
    has_chassis_anchor_ = false;
    has_locked_blade_ = false;
    pending_switch_count_ = 0;
  }

  /// Reset only phase predictor (e.g. manual mode change while robot stays stationary).
  void resetMotionOnly() {
    predictor_.reset();
    has_locked_blade_ = false;
    pending_switch_count_ = 0;
  }

  /// Optional auto-reset if robot chassis/camera translates > threshold_m from initial anchor.
  void checkChassisDisplacement(const Eigen::Vector3d& chassis_pos_world, double threshold_m = 0.20) {
    if (!has_chassis_anchor_) {
      chassis_anchor_ = chassis_pos_world;
      has_chassis_anchor_ = true;
      return;
    }
    if ((chassis_pos_world - chassis_anchor_).norm() > threshold_m) {
      plane_lock_.reset();
      chassis_anchor_ = chassis_pos_world;
    }
  }

  /**
   * @brief Process one frame of SZU 5-keypoint rune detections (supports 1 or 2 pending blades!).
   * @param t_sec       Monotonic image exposure timestamp (seconds).
   * @param K           3x3 camera intrinsic matrix.
   * @param dist_coeffs 5-element distortion vector (zeros if undistorted).
   * @param cam_p_world Camera optical center in World FLU (meters).
   * @param R_wc_flu    Camera FLU -> World FLU rotation matrix (from IMU/gimbal TF).
   * @param detections  SZU detections (class_id == 0 for pending/inactive target blades; sorted by confidence).
   * @param min_conf    Minimum class confidence to accept (default 0.25; use 0.5-0.8 on dark-exposure real camera).
   */
  VapfRuneOutput step(
      double t_sec,
      const cv::Matx33d& K,
      const cv::Vec<double, 5>& dist_coeffs,
      const Eigen::Vector3d& cam_p_world,
      const Eigen::Matrix3d& R_wc_flu,
      const std::vector<RuneDetection2D>& detections,
      double min_conf = 0.25,
      const std::optional<std::pair<cv::Point2d, double>>& intersected_center_px = std::nullopt) {
    VapfRuneOutput out;

    // Filter pending blades (class_id == 0) above min_conf, highest confidence first
    std::vector<const RuneDetection2D*> active;
    for (const auto& d : detections) {
      if (d.class_id == 0 && d.confidence >= min_conf) {
        active.push_back(&d);
      }
    }
    if (active.empty()) return out;
    std::sort(active.begin(), active.end(), [](const RuneDetection2D* a, const RuneDetection2D* b) {
      return a->confidence > b->confidence;
    });

    out.has_detection = true;

    // Feed 2D-intersected coplanar center (9th point) as a pure center-ray constraint on P
    if (intersected_center_px.has_value()) {
      plane_lock_.addCenterRayObservation(
          intersected_center_px->first, intersected_center_px->second,
          K, dist_coeffs, cam_p_world, R_wc_flu);
    }

    // Step 1: Update V-APF 3D upright plane lock using up to 2 highest-confidence pending blades,
    //         then project ALL pending detections onto the locked 3D plane as 3D phase candidates.
    struct BladeCandidate {
      double theta = 0.0;
      double sigma = 0.010;
      double conf = 0.0;
    };
    std::vector<BladeCandidate> candidates;
    candidates.reserve(active.size());
    const size_t max_plane_fuse = std::min<size_t>(active.size(), 2);
    for (size_t i = 0; i < active.size(); ++i) {
      RuneDetection2D d_use = *active[i];
      // When >=2 centerlines intersect cleanly in 2D, replace protruding R-logo with the exact coplanar 9th point!
      if (intersected_center_px.has_value() && std::abs(geom_cfg_.z_r_offset_m) < 1e-6) {
        d_use.kpts[2] = intersected_center_px->first;
      }
      if (i < max_plane_fuse) {
        if (plane_lock_.update(d_use, K, dist_coeffs, cam_p_world, R_wc_flu, /*use_prev_pose_hint=*/(i == 0))) {
          ++out.blades_fused;
        }
      }
      const auto ang_opt = plane_lock_.extractBladeAngle(d_use, K, cam_p_world, R_wc_flu, dist_coeffs);
      if (ang_opt.has_value()) {
        candidates.push_back(BladeCandidate{ang_opt->first, ang_opt->second, d_use.confidence});
      }
    }

    if (!plane_lock_.isInitialized() || candidates.empty()) return out;

    // Step 2: SZU target selection mode on 3D candidate phases:
    //   (a) If a blade is currently locked and not timed out, predict its current phase via V-APF
    //       and pick the candidate closest to predicted phase on the full 2*pi circle.
    //   (b) If closest candidate is within lock_gate_rad_, maintain lock (reset jump counter).
    //   (c) If all candidates exceed lock_gate_rad_ (outlier / 1-frame dropout / real blade switch),
    //       pick fallback (leading blade along rotation direction if >=2 candidates, matching SZU)
    //       and require switch_confirm_frames_ consecutive consistent frames before switching lock.
    //       Single-frame jumps are rejected so downstream keeps extrapolating the locked blade cleanly!
    const auto pickFallbackLeading = [&]() -> size_t {
      if (candidates.size() <= 1) return 0;
      int dir = 1;
      if (predictor_.sampleCount() >= 3) {
        const PhasePrediction p_dir = predictor_.predict(t_sec, 0.0);
        if (p_dir.valid) dir = (p_dir.direction >= 0) ? 1 : -1;
      }
      const double d01 = std::remainder(candidates[0].theta - candidates[1].theta, 2.0 * kPi);
      if (d01 > 0.0) return (dir >= 0) ? 0 : 1;
      return (dir >= 0) ? 1 : 0;
    };

    size_t primary_idx = 0;
    const bool lock_active =
        has_locked_blade_ &&
        (t_sec - locked_blade_time_sec_) >= 0.0 &&
        (t_sec - locked_blade_time_sec_) <= lock_timeout_sec_;

    if (lock_active) {
      double expected_theta = locked_blade_theta_rad_;
      const double dt_lock = t_sec - locked_blade_time_sec_;
      if (predictor_.sampleCount() >= 3) {
        const PhasePrediction pred_dt = predictor_.predict(locked_blade_time_sec_, dt_lock);
        if (pred_dt.valid) {
          expected_theta = locked_blade_theta_rad_ + pred_dt.delta_theta_rad;
        }
      }
      double best_diff = std::numeric_limits<double>::max();
      size_t best_idx = 0;
      for (size_t i = 0; i < candidates.size(); ++i) {
        const double diff = std::abs(std::remainder(candidates[i].theta - expected_theta, 2.0 * kPi));
        if (diff < best_diff) {
          best_diff = diff;
          best_idx = i;
        }
      }

      if (best_diff <= lock_gate_rad_) {
        // Matched currently locked blade continuously
        primary_idx = best_idx;
        pending_switch_count_ = 0;
      } else {
        // Candidate jumped beyond gate: SZU-style confirmation before switching target
        const size_t cand_idx = pickFallbackLeading();
        const double cand_theta = candidates[cand_idx].theta;
        if (pending_switch_count_ > 0 &&
            (t_sec - pending_switch_time_sec_) <= lock_timeout_sec_ &&
            std::abs(std::remainder(cand_theta - pending_switch_theta_rad_, 2.0 * kPi)) <= lock_gate_rad_) {
          ++pending_switch_count_;
        } else {
          pending_switch_count_ = 1;
        }
        pending_switch_theta_rad_ = cand_theta;
        pending_switch_time_sec_ = t_sec;

        if (pending_switch_count_ < switch_confirm_frames_) {
          // Reject isolated jump frame; keep previous blade lock intact
          out.plane_locked = (plane_lock_.updateCount() >= 8);
          out.plane_center_world = plane_lock_.planeCenterWorld();
          out.plane_normal_world = plane_lock_.planeNormalWorld();
          return out;
        }
        // Confirmed real target switch
        primary_idx = cand_idx;
        pending_switch_count_ = 0;
      }
    } else {
      // Cold start or timed-out lock: pick leading blade along rotation direction
      primary_idx = pickFallbackLeading();
      pending_switch_count_ = 0;
    }

    const BladeCandidate& primary = candidates[primary_idx];
    const double primary_theta = primary.theta;
    has_locked_blade_ = true;
    locked_blade_theta_rad_ = primary_theta;
    locked_blade_time_sec_ = t_sec;

    // Step 3: Feed the SZU-selected target phase into V-APF motion predictor
    predictor_.addObservation(t_sec, primary.theta, primary.sigma);

    out.plane_locked = (plane_lock_.updateCount() >= 8);
    out.active_blade_theta_rad = primary_theta;
    out.plane_center_world = plane_lock_.planeCenterWorld();
    out.plane_normal_world = plane_lock_.planeNormalWorld();
    out.ballistics = solveRuneBallistics(
        cam_p_world, plane_lock_, predictor_, t_sec, primary_theta, geom_cfg_, bal_cfg_);
    return out;
  }

  const AnisotropicUprightPlaneLock& planeLock() const { return plane_lock_; }
  const VAPFRunePhasePredictor& predictor() const { return predictor_; }
  bool isBladeLocked() const { return has_locked_blade_; }
  double lockedBladeTheta() const { return locked_blade_theta_rad_; }

  void setBladeLockParams(double timeout_sec, double gate_rad, int confirm_frames = 2) {
    lock_timeout_sec_ = timeout_sec;
    lock_gate_rad_ = gate_rad;
    switch_confirm_frames_ = std::max(1, confirm_frames);
  }

 private:
  RuneGeometryConfig geom_cfg_;
  BallisticConfig bal_cfg_;
  AnisotropicUprightPlaneLock plane_lock_;
  VAPFRunePhasePredictor predictor_;
  bool has_chassis_anchor_ = false;
  Eigen::Vector3d chassis_anchor_ = Eigen::Vector3d::Zero();
  bool has_locked_blade_ = false;
  double locked_blade_theta_rad_ = 0.0;
  double locked_blade_time_sec_ = 0.0;
  double lock_timeout_sec_ = 0.40;
  double lock_gate_rad_ = 0.55;
  int switch_confirm_frames_ = 2;
  int pending_switch_count_ = 0;
  double pending_switch_theta_rad_ = 0.0;
  double pending_switch_time_sec_ = 0.0;
};

}  // namespace vapf_rune
