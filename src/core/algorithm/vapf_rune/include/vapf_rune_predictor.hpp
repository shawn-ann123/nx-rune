#pragma once
/**
 * @file vapf_rune_predictor.hpp
 * @brief V-APF Rune MAP Phase-Integral Predictor (Small + Large Energy Mechanism)
 *        & 17mm Drag/Gravity Ballistic Solver + Idea-5 Probabilistic Ring Gate.
 *
 * Supports:
 *   - RuneMode::Small : Constant rule speed (±pi/3 rad/s), automatic CW/CCW direction lock,
 *                       re-anchored smoothed prediction (zero early-plane-drift bias!).
 *   - RuneMode::Large : Official RM sinusoidal speed rule:
 *                         omega(t) = a * sin(w*t + phi) + (2.090 - a),
 *                         a in [0.780, 1.045], w in [1.884, 2.000]
 *                       Integrated phase fit directly (NEVER differentiates theta(t)!),
 *                       16-point global phase grid + pure-Eigen MAP Levenberg-Marquardt
 *                       + calibrated posterior uncertainty sigma_theta.
 *
 * Dependencies: C++17+, Eigen3. Zero Ceres/SciPy dependency.
 */

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

#include "vapf_rune_plane_lock.hpp"

namespace vapf_rune {

enum class RuneMode {
  Small = 0,  ///< Small Energy Mechanism (constant ±pi/3 rad/s)
  Large = 1,  ///< Large Energy Mechanism (sinusoidal speed rule)
};

struct BallisticConfig {
  double bullet_speed_mps = 25.0;   ///< Muzzle velocity (17mm standard RM: 22-28 m/s)
  double drag_coeff = 0.015;        ///< Quadratic air drag coefficient k (1/m)
  double gravity_mps2 = 9.81;
  double sys_delay_s = 0.060;       ///< Exposure + inference + CAN + dial latency (s)
  double barrel_spread_rad = 0.0015;///< Mechanical 1-sigma barrel dispersion (rad)
  double ring_outer_m = 0.150;      ///< Official Big Rune outer radius (150 mm)
  double gate_min_p_hit = 0.90;     ///< Idea-5 fire gate minimum P(hit <= 150mm)
  double gate_min_p_high = 0.50;    ///< Idea-5 fire gate minimum P(>=6 ring, r <= 75mm)
};

struct PhasePrediction {
  bool valid = false;
  double theta_now_smooth = 0.0;    ///< Smoothed unwrapped angle at t_now
  double delta_theta_rad = 0.0;     ///< Predicted angular travel from t_now to t_now + lead_s
  double sigma_theta_rad = 0.35;    ///< Calibrated 1-sigma predictive angular uncertainty (rad)
  double est_a = 0.9125;            ///< Fitted Large-Rune amplitude a (0 for Small)
  double est_w = 1.942;             ///< Fitted Large-Rune angular frequency w (0 for Small)
  double est_phi = 0.0;             ///< Fitted Large-Rune phase phi
  int direction = 1;                ///< +1 CCW, -1 CW in rune-plane basis
};

struct BallisticSolution {
  bool valid = false;
  Eigen::Vector3d target_pred_world = Eigen::Vector3d::Zero();
  double distance_m = 0.0;
  double flight_time_s = 0.0;
  double total_lead_s = 0.0;
  double gravity_drop_m = 0.0;
  double aim_yaw_world_rad = 0.0;   ///< World FLU azimuth toward compensated aim point
  double aim_pitch_world_rad = 0.0; ///< World FLU elevation toward compensated aim point
  double p_hit_est = 0.0;           ///< Analytical Idea-5 P(miss <= 150 mm)
  double expected_ring_est = 0.0;   ///< Analytical Idea-5 E[Ring] (0..10)
  bool fire_advice = false;
};

inline double unwrapMod72(double raw_angle, double ref_angle) {
  double best = raw_angle;
  double best_d = std::numeric_limits<double>::max();
  for (int k = -2; k <= 2; ++k) {
    double cand = raw_angle + k * kStep72;
    const double n_turn = std::round((ref_angle - cand) / (2.0 * kPi));
    cand += n_turn * 2.0 * kPi;
    const double d = std::abs(cand - ref_angle);
    if (d < best_d) {
      best_d = d;
      best = cand;
    }
  }
  return best;
}

inline std::pair<double, double> flightTimeAndDrop(double dist_m, const BallisticConfig& cfg) {
  const double d = std::max(1.0, dist_m);
  const double k = std::max(1e-6, cfg.drag_coeff);
  const double v0 = std::max(5.0, cfg.bullet_speed_mps);
  const double tf = (std::exp(k * d) - 1.0) / (k * v0);
  const double drop = 0.5 * cfg.gravity_mps2 * tf * tf;
  return {tf, drop};
}

class VAPFRunePhasePredictor {
 public:
  explicit VAPFRunePhasePredictor(RuneMode mode = RuneMode::Large) : mode_(mode) {}

  void setMode(RuneMode mode) {
    if (mode_ != mode) {
      mode_ = mode;
      reset();
    }
  }
  RuneMode mode() const { return mode_; }

  void reset() {
    ts_.clear();
    thetas_.clear();
    weights_.clear();
  }

  int sampleCount() const { return static_cast<int>(ts_.size()); }
  double latestTheta() const { return thetas_.empty() ? 0.0 : thetas_.back(); }
  double t0() const { return ts_.empty() ? 0.0 : ts_.front(); }

  void addObservation(double t_sec, double raw_theta_rad, double sigma_theta_rad = 0.010) {
    const double w_obs = 1.0 / std::max(sigma_theta_rad * sigma_theta_rad, 1e-6);
    if (ts_.empty()) {
      ts_.push_back(t_sec);
      thetas_.push_back(raw_theta_rad);
      weights_.push_back(w_obs);
      return;
    }
    if (t_sec - ts_.back() > 1.5) {
      // Timeout / new activation run: reset motion history (plane lock stays warm!)
      reset();
      ts_.push_back(t_sec);
      thetas_.push_back(raw_theta_rad);
      weights_.push_back(w_obs);
      return;
    }
    if (std::abs(t_sec - ts_.back()) < 1e-4) {
      // Same-frame 2-blade joint update: inverse-variance merge modulo 72 deg!
      const double th = unwrapMod72(raw_theta_rad, thetas_.back());
      const double w_tot = weights_.back() + w_obs;
      thetas_.back() = (weights_.back() * thetas_.back() + w_obs * th) / w_tot;
      weights_.back() = w_tot;
      return;
    }

    double ref = thetas_.back();
    if (ts_.size() >= 2) {
      const double dt = t_sec - ts_.back();
      bool used_model_ref = false;
      if (ts_.size() >= 5) {
        const PhasePrediction pred_ref = predict(ts_.back(), dt);
        if (pred_ref.valid) {
          ref = thetas_.back() + pred_ref.delta_theta_rad;
          used_model_ref = true;
        }
      }
      if (!used_model_ref) {
        const double dt_prev = std::max(ts_.back() - ts_[ts_.size() - 2], 1e-3);
        const double v_est = std::clamp((thetas_.back() - thetas_[thetas_.size() - 2]) / dt_prev, -2.5, 2.5);
        ref = thetas_.back() + v_est * dt;
      }
    }
    const double th = unwrapMod72(raw_theta_rad, ref);

    // Keep sliding window up to 400 samples (~10s @ 40Hz or 4s @ 100Hz)
    if (ts_.size() >= 400) {
      ts_.erase(ts_.begin());
      thetas_.erase(thetas_.begin());
      weights_.erase(weights_.begin());
    }
    ts_.push_back(t_sec);
    thetas_.push_back(th);
    weights_.push_back(w_obs);
  }

  PhasePrediction predict(double t_now_sec, double lead_s) const {
    PhasePrediction res;
    const int n = static_cast<int>(ts_.size());
    if (n == 0) return res;
    res.valid = true;
    if (n < 3) {
      res.theta_now_smooth = thetas_.back();
      res.delta_theta_rad = 0.0;
      res.sigma_theta_rad = 0.35;
      return res;
    }

    const double t0 = ts_.front();
    Eigen::VectorXd t_arr(n), th_arr(n), w_arr(n);
    for (int i = 0; i < n; ++i) {
      t_arr(i) = ts_[i] - t0;
      th_arr(i) = thetas_[i];
      w_arr(i) = weights_[i];
    }
    const double t_cur = t_now_sec - t0;
    const double t_eval = t_cur + lead_s;

    // Weighted linear regression for rotation direction & fallback
    Eigen::MatrixXd X_lin(n, 2);
    X_lin.col(0).setOnes();
    X_lin.col(1) = t_arr;
    const Eigen::Matrix2d H_lin = X_lin.transpose() * w_arr.asDiagonal() * X_lin + 1e-6 * Eigen::Matrix2d::Identity();
    const Eigen::Vector2d beta_lin = H_lin.ldlt().solve(X_lin.transpose() * (w_arr.array() * th_arr.array()).matrix());
    const double sign = (beta_lin(1) >= 0.0) ? 1.0 : -1.0;
    res.direction = (sign > 0.0) ? 1 : -1;

    // ==================== SMALL ENERGY MECHANISM ====================
    if (mode_ == RuneMode::Small) {
      res.est_a = 0.0;
      res.est_w = 0.0;
      if (n >= 5) {
        const double v_rule = sign * (kPi / 3.0);
        // Recency-weighted phase offset (tau=1.2s) prevents any early plane-convergence drift!
        Eigen::VectorXd w_rec(n);
        for (int i = 0; i < n; ++i) {
          w_rec(i) = w_arr(i) * std::exp(-(t_arr(n - 1) - t_arr(i)) / 1.2);
        }
        const double th0 = (w_rec.array() * (th_arr.array() - v_rule * t_arr.array())).sum() / w_rec.sum();
        const Eigen::VectorXd residuals = th_arr.array() - (th0 + v_rule * t_arr.array());
        const double sig_res = std::sqrt((w_rec.array() * residuals.array().square()).sum() / w_rec.sum());
        res.theta_now_smooth = th0 + v_rule * t_cur;
        res.delta_theta_rad = v_rule * lead_s;
        res.sigma_theta_rad = std::max(0.008, sig_res / std::sqrt(static_cast<double>(n)) + 0.005);
        return res;
      }
      res.theta_now_smooth = beta_lin(0) + beta_lin(1) * t_cur;
      res.delta_theta_rad = beta_lin(1) * lead_s;
      res.sigma_theta_rad = 0.05;
      return res;
    }

    // ==================== LARGE ENERGY MECHANISM ====================
    if (n < 6 || t_arr(n - 1) < 0.25) {
      res.theta_now_smooth = beta_lin(0) + beta_lin(1) * t_cur;
      res.delta_theta_rad = beta_lin(1) * lead_s;
      res.sigma_theta_rad = 0.14;
      return res;
    }

    const Eigen::VectorXd y = sign * th_arr;
    Eigen::VectorXd w_eff(n);
    for (int i = 0; i < n; ++i) {
      w_eff(i) = w_arr(i) * std::exp(-(t_arr(n - 1) - t_arr(i)) / 8.0);
    }
    const Eigen::VectorXd sq_w = w_eff.array().sqrt();

    // 1) Global 16-phase grid search at nominal RM rule (a0=0.9125, w0=1.942) -> ZERO local minima!
    constexpr double a0 = 0.9125;
    constexpr double w0 = 1.942;
    double best_phi = 0.0, best_c0 = y(0), best_err = std::numeric_limits<double>::max();
    const double w_sum = w_eff.sum();
    for (int g = 0; g < 16; ++g) {
      const double phi = -kPi + (2.0 * kPi * g) / 16.0;
      const Eigen::VectorXd ft = (2.090 - a0) * t_arr.array() - (a0 / w0) * (w0 * t_arr.array() + phi).cos();
      const double c0_cand = (w_eff.array() * (y - ft).array()).sum() / w_sum;
      const double e = (w_eff.array() * (y.array() - c0_cand - ft.array()).square()).sum();
      if (e < best_err) {
        best_err = e;
        best_phi = phi;
        best_c0 = c0_cand;
      }
    }

    // 2) Pure-Eigen MAP Levenberg-Marquardt on exact RM rule manifold:
    //      y(t) = c0 + (2.090 - a)*t - (a/w)*cos(w*t + phi)
    //    with Bayesian Gaussian prior: a ~ N(0.9125, 0.08^2), w ~ N(1.942, 0.035^2)
    Eigen::Vector4d p(best_c0, a0, w0, best_phi);
    auto clampParams = [](Eigen::Vector4d& pv) {
      pv(1) = std::clamp(pv(1), 0.780, 1.045);
      pv(2) = std::clamp(pv(2), 1.884, 2.000);
      pv(3) = std::remainder(pv(3), 2.0 * kPi);
    };

    auto evalMap = [&](const Eigen::Vector4d& pv, Eigen::VectorXd& r_out, Eigen::MatrixXd* J_out) {
      const double c0 = pv(0), a = pv(1), w = pv(2), phi = pv(3);
      r_out.resize(n + 2);
      if (J_out) J_out->resize(n + 2, 4);
      for (int i = 0; i < n; ++i) {
        const double ti = t_arr(i);
        const double arg = w * ti + phi;
        const double ca = std::cos(arg);
        const double sa = std::sin(arg);
        const double pred = c0 + (2.090 - a) * ti - (a / w) * ca;
        const double sw = sq_w(i);
        r_out(i) = sw * (pred - y(i));
        if (J_out) {
          (*J_out)(i, 0) = sw;
          (*J_out)(i, 1) = sw * (-ti - ca / w);
          (*J_out)(i, 2) = sw * ((a / (w * w)) * ca + (a / w) * ti * sa);
          (*J_out)(i, 3) = sw * ((a / w) * sa);
        }
      }
      r_out(n)     = (a - 0.9125) / 0.080;
      r_out(n + 1) = (w - 1.942)  / 0.035;
      if (J_out) {
        J_out->row(n).setZero();
        (*J_out)(n, 1) = 1.0 / 0.080;
        J_out->row(n + 1).setZero();
        (*J_out)(n + 1, 2) = 1.0 / 0.035;
      }
    };

    auto huberCost = [](const Eigen::VectorXd& rv) {
      double s = 0.0;
      for (int i = 0; i < rv.size(); ++i) {
        const double a = std::abs(rv(i));
        s += (a <= 2.0) ? (0.5 * a * a) : (2.0 * (a - 1.0));
      }
      return s;
    };

    Eigen::VectorXd r, r_try;
    Eigen::MatrixXd J;
    evalMap(p, r, &J);
    double cost = huberCost(r);
    double lambda = 1e-2;
    Eigen::Matrix4d H_last = Eigen::Matrix4d::Identity();

    for (int iter = 0; iter < 20; ++iter) {
      Eigen::VectorXd wh(n + 2);
      for (int i = 0; i < n + 2; ++i) {
        const double a = std::abs(r(i));
        wh(i) = (a <= 2.0) ? 1.0 : (2.0 / a);
      }
      const Eigen::Matrix4d H = J.transpose() * wh.asDiagonal() * J;
      const Eigen::Vector4d g = J.transpose() * (wh.array() * r.array()).matrix();
      H_last = H;

      Eigen::Matrix4d H_lm = H;
      H_lm.diagonal() += lambda * (H.diagonal().array().max(1e-3)).matrix();
      const Eigen::Vector4d dp = H_lm.ldlt().solve(-g);
      if (!dp.allFinite()) break;

      Eigen::Vector4d p_try = p + dp;
      clampParams(p_try);
      evalMap(p_try, r_try, nullptr);
      const double cost_try = huberCost(r_try);
      if (cost_try < cost) {
        p = p_try;
        cost = cost_try;
        evalMap(p, r, &J);
        lambda = std::max(1e-5, lambda * 0.4);
        if (dp.norm() < 1e-6) break;
      } else {
        lambda = std::min(1e4, lambda * 4.0);
      }
    }

    const double c0_f = p(0), a_f = p(1), w_f = p(2), phi_f = p(3);
    const double y_now = c0_f + (2.090 - a_f) * t_cur - (a_f / w_f) * std::cos(w_f * t_cur + phi_f);
    const double y_hit = c0_f + (2.090 - a_f) * t_eval - (a_f / w_f) * std::cos(w_f * t_eval + phi_f);

    // Calibrated MAP posterior predictive variance at t_eval
    double chi2_sum = 0.0;
    for (int i = 0; i < n; ++i) chi2_sum += r(i) * r(i);
    const double chi2_red = std::max(1.0, chi2_sum / std::max(1, n - 4));
    const Eigen::Matrix4d Cov_p = (H_last + 1e-5 * Eigen::Matrix4d::Identity()).inverse() * chi2_red;

    const double arg_e = w_f * t_eval + phi_f;
    const double ce = std::cos(arg_e), se = std::sin(arg_e);
    Eigen::Vector4d g_eval(
        1.0,
        -t_eval - ce / w_f,
        (a_f / (w_f * w_f)) * ce + (a_f / w_f) * t_eval * se,
        (a_f / w_f) * se);
    const double var_pred = std::max(g_eval.dot(Cov_p * g_eval), 1e-6) + 0.008 * 0.008;

    res.theta_now_smooth = sign * y_now;
    res.delta_theta_rad = sign * (y_hit - y_now);
    res.sigma_theta_rad = std::sqrt(var_pred);
    res.est_a = a_f;
    res.est_w = w_f;
    res.est_phi = phi_f;
    return res;
  }

 private:
  RuneMode mode_;
  std::vector<double> ts_;
  std::vector<double> thetas_;
  std::vector<double> weights_;
};

/**
 * @brief Self-consistent ballistic + Idea-5 probabilistic ring gate solver.
 */
inline BallisticSolution solveRuneBallistics(
    const Eigen::Vector3d& cam_p_world,
    const AnisotropicUprightPlaneLock& plane_lock,
    const VAPFRunePhasePredictor& predictor,
    double t_now_sec,
    double active_blade_theta_rad,
    const RuneGeometryConfig& geom_cfg,
    const BallisticConfig& bal_cfg) {
  BallisticSolution sol;
  if (!plane_lock.isInitialized() || predictor.sampleCount() < 1) return sol;

  const Eigen::Vector3d& P_pl = plane_lock.planeCenterWorld();
  const PlaneBasis basis = makePlaneBasis(plane_lock.planeNormalWorld());

  // 2-iteration self-consistent flight time solve (accounts for blade height/distance change)
  double dist_est = (P_pl - cam_p_world).norm();
  PhasePrediction pred;
  Eigen::Vector3d P_hit = P_pl;
  double tf = 0.0, drop = 0.0, total_lead = 0.0;

  for (int it = 0; it < 2; ++it) {
    std::tie(tf, drop) = flightTimeAndDrop(dist_est, bal_cfg);
    total_lead = tf + bal_cfg.sys_delay_s;
    pred = predictor.predict(t_now_sec, total_lead);
    if (!pred.valid) return sol;

    // Snap smooth predicted phase to the currently selected active blade's 72-deg branch
    const double th_now_branch = unwrapMod72(pred.theta_now_smooth, active_blade_theta_rad);
    const double th_hit = th_now_branch + pred.delta_theta_rad;
    P_hit = P_pl + geom_cfg.r_arm_m * (std::cos(th_hit) * basis.right + std::sin(th_hit) * basis.up);
    dist_est = (P_hit - cam_p_world).norm();
  }
  std::tie(tf, drop) = flightTimeAndDrop(dist_est, bal_cfg);
  total_lead = tf + bal_cfg.sys_delay_s;

  const Eigen::Vector3d aim_pt = P_hit + Eigen::Vector3d(0.0, 0.0, drop);
  const Eigen::Vector3d d_aim = aim_pt - cam_p_world;
  const double horiz = std::hypot(d_aim.x(), d_aim.y());

  // Idea-5 analytical hit probability & expected 1-10 ring score (Rayleigh 2D radial model)
  const double sig_arc = geom_cfg.r_arm_m * pred.sigma_theta_rad;
  const double sig_depth = std::sqrt(std::max(plane_lock.centerCovWorld().trace() / 3.0, 1e-6));
  const double sig_grav = 0.125 * sig_depth;
  const double sig_spread = dist_est * bal_cfg.barrel_spread_rad;
  const double sig_tot = std::hypot(sig_arc, std::hypot(sig_grav, sig_spread));
  const double var2 = 2.0 * std::max(sig_tot * sig_tot, 1e-8);

  const double p_hit = 1.0 - std::exp(-(bal_cfg.ring_outer_m * bal_cfg.ring_outer_m) / var2);
  const double p_high = 1.0 - std::exp(-(0.075 * 0.075) / var2);

  // Analytical E[Ring] = sum_{k=1..10} P(r <= k * 0.015)
  double exp_ring = 0.0;
  for (int k = 1; k <= 10; ++k) {
    const double rk = k * (bal_cfg.ring_outer_m / 10.0);
    exp_ring += 1.0 - std::exp(-(rk * rk) / var2);
  }

  sol.valid = true;
  sol.target_pred_world = P_hit;
  sol.distance_m = dist_est;
  sol.flight_time_s = tf;
  sol.total_lead_s = total_lead;
  sol.gravity_drop_m = drop;
  sol.aim_yaw_world_rad = std::atan2(d_aim.y(), d_aim.x());
  sol.aim_pitch_world_rad = std::atan2(d_aim.z(), std::max(horiz, 1e-6));
  sol.p_hit_est = p_hit;
  sol.expected_ring_est = exp_ring;
  sol.fire_advice = (p_hit >= bal_cfg.gate_min_p_hit) && (p_high >= bal_cfg.gate_min_p_high);
  return sol;
}

}  // namespace vapf_rune
