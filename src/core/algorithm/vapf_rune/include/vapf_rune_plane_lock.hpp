#pragma once
/**
 * @file vapf_rune_plane_lock.hpp
 * @brief Ray-Aligned Anisotropic Covariance Static 3D Plane Lock for RoboMaster Energy Mechanism.
 *
 * Keypoint ordering matches SZU RobotPilots RuneDetectionModel (model-0624.onnx):
 *   kpt[0] = top    (outermost ring crosshair, radially +r_ring from blade center)
 *   kpt[1] = left   (CCW 90 deg ring crosshair)
 *   kpt[2] = point_R (central R-logo hub)
 *   kpt[3] = right  (CW 90 deg ring crosshair)
 *   kpt[4] = bottom (innermost ring crosshair, radially -r_ring from blade center)
 *
 * Dependencies: C++17+, Eigen3, OpenCV (core, calib3d). Zero Ceres/GTSAM dependency.
 */

#include <Eigen/Dense>
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

namespace vapf_rune {

constexpr double kPi = 3.14159265358979323846;
constexpr double kStep72 = 2.0 * kPi / 5.0;

struct RuneGeometryConfig {
  double r_arm_m = 0.700;       ///< Distance from R rotation axis to blade bullseye center (official RM: 0.700m)
  double r_ring_m = 0.150;      ///< Outer ring crosshair radius of the 4 blade corners (official RM: 0.150m)
  double z_r_offset_m = 0.0;    ///< Forward protrusion of R-logo from blade plane (0.0 for default coplanar; e.g. 0.16 if calibrated)
  double sigma_px_base = 1.8;   ///< Base 2D keypoint pixel std (SZU model-0624 typical ~1.5-2.0 px at 1440x1080)
  bool enable_arm_line_constraint = true; ///< Enable 9th-point 2D center ray + centerline blade-angle estimation
  double center_ray_sigma_m = 0.015;      ///< Perpendicular 3D ray distance noise scale (m) for 2D-intersected center ray
};

struct RuneDetection2D {
  int class_id = 0;                         ///< 0: inactive (pending), 1: small_activated, 2: big_activated
  double confidence = 0.0;                  ///< Detection class confidence
  std::array<cv::Point2d, 5> kpts{};        ///< Pixel coords: 0:top, 1:left, 2:R, 3:right, 4:bottom
  std::array<double, 5> kpt_confs{1,1,1,1,1};
  bool has_arm_line = false;                ///< Whether Method-4 subpixel light-arm centerline passed offset gate
  cv::Point2d arm_p1{0.0, 0.0};             ///< Inner endpoint on fitted light-arm centerline (px)
  cv::Point2d arm_p2{0.0, 0.0};             ///< Outer endpoint on fitted light-arm centerline (px)
  double arm_line_weight = 1.0;             ///< Relative weight for light-arm centerline constraint
};

struct SingleFramePnPCov {
  bool valid = false;
  cv::Vec3d rvec{0, 0, 0};
  cv::Vec3d tvec{0, 0, 0};
  Eigen::Matrix3d R_cm = Eigen::Matrix3d::Identity();  ///< Local blade frame -> Camera RDF
  Eigen::Vector3d t_cam = Eigen::Vector3d::Zero();     ///< Blade-plane R origin in Camera RDF
  Eigen::Vector3d n_cam = Eigen::Vector3d(0, 0, -1);   ///< Outward rune normal in Camera RDF
  Eigen::Matrix3d Cov_t_cam = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d Cov_n_cam = Eigen::Matrix3d::Identity();
  double reproj_err_px = 999.0;
};

struct PlaneBasis {
  Eigen::Vector3d right;   ///< Horizontal tangent in rune plane (right when facing rune front)
  Eigen::Vector3d up;      ///< Upward tangent in rune plane (+Z aligned)
  Eigen::Vector3d normal;  ///< Outward normal toward camera
};

inline Eigen::Matrix3d fluToRdfMatrix() {
  // World/Camera FLU (+X fwd, +Y left, +Z up) -> Optical RDF (+X right=-Y, +Y down=-Z, +Z fwd=+X)
  Eigen::Matrix3d R;
  R << 0.0, -1.0,  0.0,
       0.0,  0.0, -1.0,
       1.0,  0.0,  0.0;
  return R;
}

inline PlaneBasis makePlaneBasis(const Eigen::Vector3d& n_in) {
  Eigen::Vector3d n = n_in.normalized();
  Eigen::Vector3d right = n.cross(Eigen::Vector3d(0.0, 0.0, 1.0));
  if (right.norm() < 1e-4) {
    right = n.cross(Eigen::Vector3d(1.0, 0.0, 0.0));
  }
  right.normalize();
  Eigen::Vector3d up = right.cross(n).normalized();
  if (up.z() < 0.0) {
    up = -up;
    right = -right;
  }
  return {right, up, n};
}

inline Eigen::Vector3d pixelToWorldRay(
    const Eigen::Matrix3d& R_wc_flu,
    const cv::Matx33d& K,
    double u, double v) {
  const double fx = K(0, 0), fy = K(1, 1), cx = K(0, 2), cy = K(1, 2);
  Eigen::Vector3d d_rdf((u - cx) / fx, (v - cy) / fy, 1.0);
  // M_rdf_to_world = R_wc_flu * R_flu_to_rdf^T
  Eigen::Vector3d d_flu(d_rdf.z(), -d_rdf.x(), -d_rdf.y());
  return (R_wc_flu * d_flu).normalized();
}

inline Eigen::Vector3d pixelToWorldRayUndist(
    const Eigen::Matrix3d& R_wc_flu,
    const cv::Matx33d& K,
    const cv::Vec<double, 5>& dist_coeffs,
    double u, double v) {
  bool has_dist = false;
  for (int i = 0; i < 5; ++i) {
    if (std::abs(dist_coeffs[i]) > 1e-9) {
      has_dist = true;
      break;
    }
  }
  if (!has_dist) {
    return pixelToWorldRay(R_wc_flu, K, u, v);
  }
  std::vector<cv::Point2d> src{cv::Point2d(u, v)}, dst;
  cv::undistortPoints(src, dst, cv::Mat(K), cv::Mat(dist_coeffs));
  Eigen::Vector3d d_rdf(dst[0].x, dst[0].y, 1.0);
  Eigen::Vector3d d_flu(d_rdf.z(), -d_rdf.x(), -d_rdf.y());
  return (R_wc_flu * d_flu).normalized();
}

inline std::optional<Eigen::Vector3d> intersectRayPlane(
    const Eigen::Vector3d& cam_p_world,
    const Eigen::Vector3d& ray_dir_world,
    const Eigen::Vector3d& plane_point_world,
    const Eigen::Vector3d& plane_normal_world) {
  const double denom = ray_dir_world.dot(plane_normal_world);
  if (std::abs(denom) < 1e-4) return std::nullopt;
  const double t = (plane_point_world - cam_p_world).dot(plane_normal_world) / denom;
  if (t <= 0.5) return std::nullopt;
  return cam_p_world + t * ray_dir_world;
}

inline std::vector<cv::Point3d> buildRuneObjectPoints(const RuneGeometryConfig& cfg) {
  return {
      cv::Point3d(cfg.r_arm_m + cfg.r_ring_m,  0.0,           0.0),              // 0: top
      cv::Point3d(cfg.r_arm_m,                +cfg.r_ring_m,  0.0),              // 1: left (CCW)
      cv::Point3d(0.0,                         0.0,           cfg.z_r_offset_m), // 2: point_R
      cv::Point3d(cfg.r_arm_m,                -cfg.r_ring_m,  0.0),              // 3: right (CW)
      cv::Point3d(cfg.r_arm_m - cfg.r_ring_m,  0.0,           0.0),              // 4: bottom
  };
}

/**
 * @brief Solve 5-point PnP and compute analytical Gauss-Newton 6x6 Fisher information & pose covariance.
 */
inline SingleFramePnPCov solveRunePnPWithCov(
    const RuneDetection2D& det,
    const cv::Matx33d& K,
    const cv::Vec<double, 5>& dist_coeffs,
    const RuneGeometryConfig& cfg,
    const std::optional<std::pair<cv::Vec3d, cv::Vec3d>>& prev_pose = std::nullopt) {
  SingleFramePnPCov out;
  const auto obj_pts = buildRuneObjectPoints(cfg);
  std::vector<cv::Point2d> img_pts(det.kpts.begin(), det.kpts.end());
  const cv::Mat K_mat(K);
  const cv::Mat dist_mat(dist_coeffs);

  const bool is_coplanar = std::abs(cfg.z_r_offset_m) < 1e-6;
  std::vector<int> methods;
  if (is_coplanar) {
    methods = {cv::SOLVEPNP_IPPE, cv::SOLVEPNP_ITERATIVE};
  } else {
    methods = {cv::SOLVEPNP_ITERATIVE, cv::SOLVEPNP_EPNP};
  }

  double best_score = std::numeric_limits<double>::max();
  cv::Vec3d best_rv, best_tv;
  Eigen::Matrix3d best_Rcm = Eigen::Matrix3d::Identity();
  double best_err = 999.0;
  bool found = false;

  const std::vector<bool> guess_modes = prev_pose.has_value()
      ? std::vector<bool>{true, false}
      : std::vector<bool>{false};

  for (bool use_guess : guess_modes) {
    for (int method : methods) {
      if (use_guess && method != cv::SOLVEPNP_ITERATIVE) continue;
      cv::Vec3d rv, tv;
      if (use_guess) {
        rv = prev_pose->first;
        tv = prev_pose->second;
      }
      bool ok = false;
      try {
        ok = cv::solvePnP(obj_pts, img_pts, K_mat, dist_mat, rv, tv, use_guess, method);
      } catch (const cv::Exception&) {
        continue;
      }
      if (!ok || !std::isfinite(tv[0]) || !std::isfinite(tv[1]) || !std::isfinite(tv[2])) continue;
      if (tv[2] < 2.0 || tv[2] > 20.0) continue;

      cv::Mat R_cv;
      cv::Rodrigues(rv, R_cv);
      Eigen::Matrix3d R_cm;
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
          R_cm(r, c) = R_cv.at<double>(r, c);
      // Outward normal (+Z local) must face camera (-Z optical)
      if (R_cm(2, 2) > -0.15) continue;

      std::vector<cv::Point2d> proj;
      cv::projectPoints(obj_pts, rv, tv, K_mat, dist_mat, proj);
      double err_sum = 0.0;
      for (int k = 0; k < 5; ++k) {
        err_sum += cv::norm(proj[k] - img_pts[k]);
      }
      const double err = err_sum / 5.0;
      double score = err;
      if (prev_pose.has_value()) {
        score += 0.25 * cv::norm(tv - prev_pose->second);
      }
      if (score < best_score) {
        best_score = score;
        best_err = err;
        best_rv = rv;
        best_tv = tv;
        best_Rcm = R_cm;
        found = true;
      }
    }
  }

  if (!found) return out;

  // Analytical projection Jacobian w.r.t. [rvec(3), tvec(3)]
  std::vector<cv::Point2d> proj_dummy;
  cv::Mat J_cv;
  cv::projectPoints(obj_pts, best_rv, best_tv, K_mat, dist_mat, proj_dummy, J_cv);
  Eigen::Matrix<double, 10, 6> J_pose;
  for (int r = 0; r < 10; ++r)
    for (int c = 0; c < 6; ++c)
      J_pose(r, c) = J_cv.at<double>(r, c);

  const double sigma_eff = std::hypot(cfg.sigma_px_base, 0.65 * best_err);
  Eigen::Matrix<double, 10, 1> w_vec;
  for (int k = 0; k < 5; ++k) {
    const double kc = std::max(0.25, det.kpt_confs[k]);
    const double wk = (kc * kc) / (sigma_eff * sigma_eff);
    w_vec(2 * k) = wk;
    w_vec(2 * k + 1) = wk;
  }

  Eigen::Matrix<double, 6, 6> H = J_pose.transpose() * w_vec.asDiagonal() * J_pose;
  H.diagonal() += (Eigen::Matrix<double, 6, 1>() << 1e-4, 1e-4, 1e-4, 1e-5, 1e-5, 1e-5).finished();
  const Eigen::Matrix<double, 6, 6> Cov6 = H.ldlt().solve(Eigen::Matrix<double, 6, 6>::Identity());

  const Eigen::Vector3d n_cam = best_Rcm.col(2);
  Eigen::Matrix3d skew_n;
  skew_n << 0.0, -n_cam.z(), n_cam.y(),
            n_cam.z(), 0.0, -n_cam.x(),
           -n_cam.y(), n_cam.x(), 0.0;

  out.valid = true;
  out.rvec = best_rv;
  out.tvec = best_tv;
  out.R_cm = best_Rcm;
  out.t_cam = Eigen::Vector3d(best_tv[0], best_tv[1], best_tv[2]);
  out.n_cam = n_cam;
  out.reproj_err_px = best_err;
  out.Cov_t_cam = Cov6.block<3, 3>(3, 3);
  out.Cov_n_cam = skew_n * Cov6.block<3, 3>(0, 0) * skew_n.transpose() + 1e-5 * Eigen::Matrix3d::Identity();
  return out;
}

/**
 * @brief Static 3D Upright Plane Information Filter + Coplanar 4-Corner Circle/Scale Refinement.
 *
 * Eliminates:
 *   1. Single-frame PnP depth explosion (±500-1200mm -> ~10-15mm)
 *   2. Out-of-plane pitch tilt hallucination (13-30 deg -> <0.5 deg)
 *   3. Uncalibrated R-logo protrusion parallax bias (even with z_R = 0!)
 *
 * Note: Call reset() ONLY when robot chassis moves significantly (e.g. > 0.15m) or on new match/target side.
 *       Do NOT reset across 2.5s blade timeouts when chassis is stationary!
 */
class AnisotropicUprightPlaneLock {
 public:
  struct RayBundle {
    Eigen::Vector3d cam_p;
    Eigen::Vector3d d_c;
    std::array<Eigen::Vector3d, 4> d_corners;
    double w_sqrt = 1.0;
  };

  struct CenterRayObs {
    Eigen::Vector3d cam_p;
    Eigen::Vector3d d_center;
    Eigen::Vector3d u1;  ///< Orthonormal basis 1 perpendicular to d_center
    Eigen::Vector3d u2;  ///< Orthonormal basis 2 perpendicular to d_center
    double w_sqrt = 1.0;
  };

  explicit AnisotropicUprightPlaneLock(const RuneGeometryConfig& cfg = {}) : cfg_(cfg) {
    reset();
  }

  void reset() {
    Lambda_P_.setZero();
    eta_P_.setZero();
    psi_sum_w_ = 0.0;
    psi_cos_ = 0.0;
    psi_sin_ = 0.0;
    n_updates_ = 0;
    consecutive_rejects_ = 0;
    has_pnp_ = false;
    has_est_ = false;
    P_pnp_.setZero();
    P_est_.setZero();
    n_est_ = Eigen::Vector3d(1, 0, 0);
    psi_est_ = 0.0;
    Cov_P_ = Eigen::Matrix3d::Identity();
    ray_obs_.clear();
    center_rays_.clear();
    prev_pnp_.reset();
  }

  bool isInitialized() const { return has_est_; }
  int updateCount() const { return n_updates_; }
  const Eigen::Vector3d& planeCenterWorld() const { return P_est_; }
  const Eigen::Vector3d& planeNormalWorld() const { return n_est_; }
  const Eigen::Matrix3d& centerCovWorld() const { return Cov_P_; }
  double planeYawRad() const { return psi_est_; }

  /**
   * @brief Fuse one blade detection (call multiple times per frame if 2 pending blades are detected!).
   */
  bool update(
      const RuneDetection2D& det,
      const cv::Matx33d& K,
      const cv::Vec<double, 5>& dist_coeffs,
      const Eigen::Vector3d& cam_p_world,
      const Eigen::Matrix3d& R_wc_flu,
      bool use_prev_pose_hint = true) {
    const auto pnp = solveRunePnPWithCov(
        det, K, dist_coeffs, cfg_, use_prev_pose_hint ? prev_pnp_ : std::nullopt);
    if (!pnp.valid) return false;
    if (use_prev_pose_hint) {
      prev_pnp_ = std::make_pair(pnp.rvec, pnp.tvec);
    }

    // Transform Camera RDF -> World FLU
    const Eigen::Matrix3d M = R_wc_flu * fluToRdfMatrix().transpose();
    const Eigen::Vector3d P_obs = cam_p_world + M * pnp.t_cam;
    Eigen::Vector3d n_obs = (M * pnp.n_cam).normalized();
    const double infl = 1.0 + std::pow(pnp.reproj_err_px / 6.0, 2);
    const Eigen::Matrix3d C_P = (M * pnp.Cov_t_cam * M.transpose()) * infl;
    const Eigen::Matrix3d C_n = (M * pnp.Cov_n_cam * M.transpose()) * infl;

    // Mahalanobis robust gating against PnP flips (+ anti-lockup watchdog)
    double w_hub = 1.0;
    if (n_updates_ >= 3 && has_pnp_) {
      const Eigen::Matrix3d Cov_cur = (Lambda_P_ + 1e-6 * Eigen::Matrix3d::Identity()).inverse();
      const Eigen::Matrix3d S = C_P + Cov_cur;
      const Eigen::Vector3d diff = P_obs - P_pnp_;
      const double m2 = diff.dot(S.ldlt().solve(diff));
      if (!std::isfinite(m2) || m2 > 25.0) {
        if (++consecutive_rejects_ >= 60) {
          reset();
        }
        return false;
      }
      consecutive_rejects_ = 0;
      if (m2 > 4.0) w_hub = 2.0 / std::sqrt(m2);
    }

    // 1) Anisotropic 3D position information accumulation
    const Eigen::Matrix3d L_P = C_P.ldlt().solve(Eigen::Matrix3d::Identity()) * w_hub;
    if (!L_P.allFinite()) return false;
    Lambda_P_ += L_P;
    eta_P_ += L_P * P_obs;
    const Eigen::Matrix3d Cov_pnp = (Lambda_P_ + 1e-6 * Eigen::Matrix3d::Identity()).inverse();
    P_pnp_ = Cov_pnp * eta_P_;
    has_pnp_ = true;

    // 2) Upright 1-DOF plane horizontal yaw update (n_z = 0 physical constraint)
    const double n_xy_norm = std::hypot(n_obs.x(), n_obs.y());
    double psi_pnp = psi_est_;
    if (n_xy_norm > 0.25) {
      double psi_obs = std::atan2(n_obs.y(), n_obs.x());
      const Eigen::Vector3d t_vec(-std::sin(psi_obs), std::cos(psi_obs), 0.0);
      const double var_psi = std::max(t_vec.dot(C_n * t_vec), 0.015 * 0.015);
      const double w_psi = w_hub / var_psi;
      if (has_est_) {
        double d_psi = std::remainder(psi_obs - psi_est_, 2.0 * kPi);
        if (std::abs(d_psi) > 0.5 * kPi) psi_obs += kPi;
      }
      psi_sum_w_ += w_psi;
      psi_cos_ += w_psi * std::cos(psi_obs);
      psi_sin_ += w_psi * std::sin(psi_obs);
      psi_pnp = std::atan2(psi_sin_, psi_cos_);
    }

    ++n_updates_;
    if (!has_est_ || ray_obs_.size() < 8) {
      P_est_ = P_pnp_;
      Cov_P_ = Cov_pnp;
      psi_est_ = psi_pnp;
      n_est_ = Eigen::Vector3d(std::cos(psi_est_), std::sin(psi_est_), 0.0);
      has_est_ = true;
    }

    // 3) Store strictly coplanar 4-corner ray bundle (zero R-logo parallax bias!)
    RayBundle rb;
    rb.cam_p = cam_p_world;
    const std::array<int, 4> cidx{0, 1, 3, 4};
    double uc = 0.0, vc = 0.0, kc_sum = 0.0;
    for (int j = 0; j < 4; ++j) {
      const auto& pt = det.kpts[cidx[j]];
      rb.d_corners[j] = pixelToWorldRayUndist(R_wc_flu, K, dist_coeffs, pt.x, pt.y);
      uc += pt.x;
      vc += pt.y;
      kc_sum += det.kpt_confs[cidx[j]];
    }
    rb.d_c = pixelToWorldRayUndist(R_wc_flu, K, dist_coeffs, 0.25 * uc, 0.25 * vc);
    rb.w_sqrt = std::sqrt(w_hub) * std::max(0.3, 0.25 * kc_sum);

    // Ring buffer cap (keep up to 180 diverse observations)
    if (ray_obs_.size() >= 180) {
      ray_obs_.erase(ray_obs_.begin());
    }
    ray_obs_.push_back(rb);

    if (ray_obs_.size() >= 8 && (ray_obs_.size() <= 25 || (ray_obs_.size() % 3 == 0))) {
      refineFromBladeRays();
    }
    return true;
  }

  /**
   * @brief Add the 2D-intersected coplanar center point (9th point) as a pure 3D optical ray
   *        constraining ONLY the 3D center P (completely decoupled from plane yaw psi!).
   */
  void addCenterRayObservation(
      const cv::Point2d& center_px,
      double weight,
      const cv::Matx33d& K,
      const cv::Vec<double, 5>& dist_coeffs,
      const Eigen::Vector3d& cam_p_world,
      const Eigen::Matrix3d& R_wc_flu) {
    if (!cfg_.enable_arm_line_constraint) return;
    CenterRayObs obs;
    obs.cam_p = cam_p_world;
    obs.d_center = pixelToWorldRayUndist(R_wc_flu, K, dist_coeffs, center_px.x, center_px.y);
    Eigen::Vector3d ref = (std::abs(obs.d_center.z()) < 0.9)
        ? Eigen::Vector3d(0.0, 0.0, 1.0)
        : Eigen::Vector3d(1.0, 0.0, 0.0);
    obs.u1 = obs.d_center.cross(ref).normalized();
    obs.u2 = obs.d_center.cross(obs.u1).normalized();
    obs.w_sqrt = std::sqrt(std::max(0.1, weight));
    if (center_rays_.size() >= 90) {
      center_rays_.erase(center_rays_.begin());
    }
    center_rays_.push_back(obs);
  }

  /**
   * @brief Project 4 blade-corner rays onto the locked 3D plane (and fuse with light-arm
   *        centerline direction when available — completely independent of center P error!).
   */
  std::optional<std::pair<double, double>> extractBladeAngle(
      const RuneDetection2D& det,
      const cv::Matx33d& K,
      const Eigen::Vector3d& cam_p_world,
      const Eigen::Matrix3d& R_wc_flu,
      const cv::Vec<double, 5>& dist_coeffs = cv::Vec<double, 5>(0, 0, 0, 0, 0)) const {
    if (!has_est_) return std::nullopt;
    const PlaneBasis basis = makePlaneBasis(n_est_);
    const std::array<int, 4> cidx{0, 1, 3, 4};
    Eigen::Vector3d pb = Eigen::Vector3d::Zero();
    double kc_sum = 0.0;
    for (int j = 0; j < 4; ++j) {
      const auto& pt = det.kpts[cidx[j]];
      const Eigen::Vector3d ray = pixelToWorldRayUndist(R_wc_flu, K, dist_coeffs, pt.x, pt.y);
      const auto hit = intersectRayPlane(cam_p_world, ray, P_est_, basis.normal);
      if (!hit.has_value()) return std::nullopt;
      pb += *hit;
      kc_sum += det.kpt_confs[cidx[j]];
    }
    pb *= 0.25;
    const Eigen::Vector3d vec = pb - P_est_;
    const double theta_4pt = std::atan2(vec.dot(basis.up), vec.dot(basis.right));
    const double mean_kc = std::max(0.3, 0.25 * kc_sum);
    const double sigma_4pt = 0.008 / mean_kc;

    // Pure angle fusion from Method-4 light-arm centerline (decoupled from P_est position!)
    if (cfg_.enable_arm_line_constraint && det.has_arm_line) {
      const Eigen::Vector3d r1 = pixelToWorldRayUndist(R_wc_flu, K, dist_coeffs, det.arm_p1.x, det.arm_p1.y);
      const Eigen::Vector3d r2 = pixelToWorldRayUndist(R_wc_flu, K, dist_coeffs, det.arm_p2.x, det.arm_p2.y);
      const auto q1 = intersectRayPlane(cam_p_world, r1, P_est_, basis.normal);
      const auto q2 = intersectRayPlane(cam_p_world, r2, P_est_, basis.normal);
      if (q1.has_value() && q2.has_value()) {
        const Eigen::Vector3d l_vec = *q2 - *q1;
        if (l_vec.norm() > 1e-4) {
          const double theta_arm = std::atan2(l_vec.dot(basis.up), l_vec.dot(basis.right));
          const double diff = std::remainder(theta_arm - theta_4pt, 2.0 * kPi);
          if (std::abs(diff) < 0.087) {  // consistency gate: within 5 deg of 4-corner angle
            constexpr double sigma_arm = 0.0035;
            const double w_4pt = 1.0 / (sigma_4pt * sigma_4pt);
            const double w_arm = 1.0 / (sigma_arm * sigma_arm);
            const double w_tot = w_4pt + w_arm;
            const double theta_fused = theta_4pt + (w_arm / w_tot) * diff;
            const double sigma_fused = 1.0 / std::sqrt(w_tot);
            return std::make_pair(theta_fused, sigma_fused);
          }
        }
      }
    }
    return std::make_pair(theta_4pt, sigma_4pt);
  }

 private:
  void refineFromBladeRays() {
    const size_t n_obs = ray_obs_.size();
    if (n_obs < 4 || !has_est_) return;

    // Check angular sweep coverage via circular resultant length R
    const PlaneBasis basis = makePlaneBasis(n_est_);
    double sum_c = 0.0, sum_s = 0.0;
    int cnt = 0;
    for (const auto& obs : ray_obs_) {
      const double den = obs.d_c.dot(basis.normal);
      if (std::abs(den) < 0.15) continue;
      const Eigen::Vector3d pb = obs.cam_p + ((P_est_ - obs.cam_p).dot(basis.normal) / den) * obs.d_c;
      const Eigen::Vector3d v = pb - P_est_;
      const double ang = std::atan2(v.dot(basis.up), v.dot(basis.right));
      sum_c += std::cos(ang);
      sum_s += std::sin(ang);
      ++cnt;
    }
    if (cnt < 8) return;
    const double R_res = std::hypot(sum_c / cnt, sum_s / cnt);
    if (R_res > 0.96) return;

    // Subsample up to 60 evenly spaced ray bundles for <0.2ms pure-Eigen LM solve
    const size_t stride = std::max<size_t>(1, n_obs / 60);
    std::vector<const RayBundle*> sub;
    sub.reserve(64);
    for (size_t i = 0; i < n_obs; i += stride) {
      sub.push_back(&ray_obs_[i]);
    }

    // Subsample up to 30 2D-intersected coplanar center rays (pure P constraint, zero psi coupling!)
    std::vector<const CenterRayObs*> sub_center;
    if (cfg_.enable_arm_line_constraint && !center_rays_.empty()) {
      const size_t cstride = std::max<size_t>(1, center_rays_.size() / 30);
      sub_center.reserve(32);
      for (size_t i = 0; i < center_rays_.size(); i += cstride) {
        sub_center.push_back(&center_rays_[i]);
      }
    }

    Eigen::Vector4d x(P_est_.x(), P_est_.y(), P_est_.z(), psi_est_);
    const Eigen::Vector3d P0 = P_pnp_;
    const double psi0 = psi_est_;
    const double inv_cray_sig = 1.0 / std::max(cfg_.center_ray_sigma_m, 1e-4);

    auto evalResiduals = [&](const Eigen::Vector4d& xv, Eigen::VectorXd& r_out) {
      const Eigen::Vector3d P = xv.head<3>();
      const double psi = xv(3);
      const Eigen::Vector3d n(std::cos(psi), std::sin(psi), 0.0);
      const int m = static_cast<int>(sub.size()) * 2 + static_cast<int>(sub_center.size()) * 2 + 4;
      r_out.resize(m);
      int idx = 0;
      for (const auto* obs : sub) {
        const double den_c = obs->d_c.dot(n);
        if (den_c > -0.15) {
          r_out(idx++) = 5.0;
          r_out(idx++) = 5.0;
          continue;
        }
        const double num = (P - obs->cam_p).dot(n);
        const Eigen::Vector3d pb = obs->cam_p + (num / den_c) * obs->d_c;
        const double arm_err = ((pb - P).norm() - cfg_.r_arm_m) / 0.010;
        double r_sum = 0.0;
        for (int j = 0; j < 4; ++j) {
          const double dk_den = obs->d_corners[j].dot(n);
          const Eigen::Vector3d pk = obs->cam_p + (num / dk_den) * obs->d_corners[j];
          r_sum += (pk - pb).norm();
        }
        const double ring_err = (0.25 * r_sum - cfg_.r_ring_m) / 0.012;
        r_out(idx++) = obs->w_sqrt * arm_err;
        r_out(idx++) = obs->w_sqrt * ring_err;
      }
      // Pure 3D optical-ray constraints on center P from 2D centerline intersections (9th point)
      for (const auto* co : sub_center) {
        const Eigen::Vector3d v = P - co->cam_p;
        r_out(idx++) = co->w_sqrt * (v.dot(co->u1) * inv_cray_sig);
        r_out(idx++) = co->w_sqrt * (v.dot(co->u2) * inv_cray_sig);
      }
      // Weak PnP regularization (allows correcting up to ~180mm uncalibrated z_R parallax bias!)
      r_out(idx++) = (P.x() - P0.x()) / 0.25;
      r_out(idx++) = (P.y() - P0.y()) / 0.25;
      r_out(idx++) = (P.z() - P0.z()) / 0.25;
      r_out(idx++) = std::remainder(psi - psi0, 2.0 * kPi) / 0.45;
    };

    // Pure-Eigen Huber-IRLS Levenberg-Marquardt (12 iterations max, < 0.2 ms!)
    double lambda = 1e-2;
    Eigen::VectorXd r, r_pert, r_try;
    evalResiduals(x, r);
    const auto huberCost = [](const Eigen::VectorXd& rv) {
      double s = 0.0;
      constexpr double c = 2.0;
      for (int i = 0; i < rv.size(); ++i) {
        const double a = std::abs(rv(i));
        s += (a <= c) ? (0.5 * a * a) : (c * (a - 0.5 * c));
      }
      return s;
    };
    double cost = huberCost(r);

    Eigen::Matrix4d H_final = Eigen::Matrix4d::Identity();
    const double eps[4] = {1e-4, 1e-4, 1e-4, 1e-4};

    for (int iter = 0; iter < 12; ++iter) {
      const int m = static_cast<int>(r.size());
      Eigen::MatrixXd J(m, 4);
      for (int j = 0; j < 4; ++j) {
        Eigen::Vector4d xp = x;
        xp(j) += eps[j];
        evalResiduals(xp, r_pert);
        J.col(j) = (r_pert - r) / eps[j];
      }
      // Huber weights
      Eigen::VectorXd w_h(m);
      for (int i = 0; i < m; ++i) {
        const double a = std::abs(r(i));
        w_h(i) = (a <= 2.0) ? 1.0 : (2.0 / a);
      }
      const Eigen::Matrix4d H = J.transpose() * w_h.asDiagonal() * J;
      const Eigen::Vector4d g = J.transpose() * (w_h.array() * r.array()).matrix();
      H_final = H;

      Eigen::Matrix4d H_lm = H;
      H_lm.diagonal() += lambda * (H.diagonal().array().max(1e-3)).matrix();
      const Eigen::Vector4d dx = H_lm.ldlt().solve(-g);
      if (!dx.allFinite()) break;

      const Eigen::Vector4d x_try = x + dx;
      evalResiduals(x_try, r_try);
      const double cost_try = huberCost(r_try);
      if (cost_try < cost) {
        x = x_try;
        r = r_try;
        cost = cost_try;
        lambda = std::max(1e-5, lambda * 0.4);
        if (dx.norm() < 1e-5) break;
      } else {
        lambda = std::min(1e4, lambda * 4.0);
      }
    }

    const Eigen::Vector3d P_new = x.head<3>();
    const double d_check = (P_new - sub.back()->cam_p).norm();
    if (std::isfinite(d_check) && d_check > 2.5 && d_check < 16.0) {
      P_est_ = P_new;
      psi_est_ = std::remainder(x(3), 2.0 * kPi);
      n_est_ = Eigen::Vector3d(std::cos(psi_est_), std::sin(psi_est_), 0.0);
      const Eigen::Matrix4d C4 = (H_final + 1e-4 * Eigen::Matrix4d::Identity()).inverse();
      Cov_P_ = C4.block<3, 3>(0, 0);
    }
  }

  RuneGeometryConfig cfg_;
  Eigen::Matrix3d Lambda_P_;
  Eigen::Vector3d eta_P_;
  double psi_sum_w_ = 0.0;
  double psi_cos_ = 0.0;
  double psi_sin_ = 0.0;
  int n_updates_ = 0;
  int consecutive_rejects_ = 0;
  bool has_pnp_ = false;
  bool has_est_ = false;
  Eigen::Vector3d P_pnp_;
  Eigen::Vector3d P_est_;
  Eigen::Vector3d n_est_;
  double psi_est_ = 0.0;
  Eigen::Matrix3d Cov_P_;
  std::vector<RayBundle> ray_obs_;
  std::vector<CenterRayObs> center_rays_;
  std::optional<std::pair<cv::Vec3d, cv::Vec3d>> prev_pnp_;
};

}  // namespace vapf_rune
