#pragma once
/**
 * @file vapf_arm_centerline.hpp
 * @brief Ultra-fast (< 30 us, zero heap allocation) Method-4 + 2-Iteration
 *        Subpixel Light-Arm Centerline Extractor for RoboMaster Energy Mechanism.
 *
 * Avoids all expensive traditional-CV operations (no cv::split, no GaussianBlur,
 * no cv::threshold, no findContours, no ROI cv::Mat allocation).
 * Instead, samples ~14 normal 1D slices directly from raw BGR memory (~400 pixels total),
 * computes per-slice FWHM grayscale centroids, and fits a 2D line via closed-form
 * 2x2 Huber-IRLS (2 iterations with corridor tightening + offset gating).
 */

#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace vapf_rune {

struct ArmCenterlineConfig {
  int num_slices = 14;              ///< Longitudinal normal slices along the arm (max 16)
  double s_start = 0.24;            ///< Start fraction from point_R toward armor center
  double s_end = 0.72;              ///< End fraction from point_R toward armor center
  double half_w_ratio_iter1 = 0.26; ///< Iter-1 half-corridor width / ring_diam_px
  double half_w_ratio_iter2 = 0.16; ///< Iter-2 tightened half-corridor width / ring_diam_px
  float fwhm_ratio = 0.45f;         ///< Per-slice FWHM adaptive threshold ratio
  float min_contrast = 18.0f;       ///< Minimum per-slice peak-to-floor contrast
  int min_valid_slices = 5;         ///< Minimum valid slices required for line fit
  double max_offset_ratio = 0.25;   ///< Offset gate: |perp_offset| <= ratio * ring_diam_px
  double huber_delta_px = 1.5;      ///< Huber IRLS cutoff (pixels)
};

struct ArmCenterlineResult {
  bool valid = false;
  cv::Point2d p1{0.0, 0.0};         ///< Inner endpoint on fitted centerline (near R)
  cv::Point2d p2{0.0, 0.0};         ///< Outer endpoint on fitted centerline (near armor)
  cv::Point2d dir{1.0, 0.0};        ///< Unit direction vector pointing R -> armor
  double offset_px = 0.0;           ///< Perpendicular offset from NN corridor midpoint (px)
  double rms_px = 0.0;              ///< Perpendicular RMS residual of slice centroids (px)
  int valid_slices = 0;             ///< Number of valid slices in final iteration
};

namespace detail {

inline float sampleColorResponse(const cv::Mat& bgr, int x, int y, bool is_blue) {
  const uint8_t* p = bgr.ptr<uint8_t>(y) + x * 3;
  const float b = static_cast<float>(p[0]);
  const float g = static_cast<float>(p[1]);
  const float r = static_cast<float>(p[2]);
  float resp = is_blue ? (b - 0.5f * (r + g)) : (r - 0.5f * (b + g));
  // Anti-overexposure: saturated white LED core still contributes positively
  if (r > 220.0f && g > 220.0f && b > 220.0f) {
    resp = std::max(resp, 180.0f);
  }
  return resp > 0.0f ? resp : 0.0f;
}

struct Line2D {
  bool valid = false;
  double cx = 0.0;
  double cy = 0.0;
  double dx = 1.0;
  double dy = 0.0;
  double rms = 0.0;
};

/// Closed-form 2x2 weighted PCA + 3-step Huber IRLS line fit on stack arrays (zero alloc).
inline Line2D fitLineHuber2D(
    const double* px,
    const double* py,
    int n,
    double ref_dx,
    double ref_dy,
    double huber_c) {
  Line2D out;
  if (n < 2) return out;

  std::array<double, 16> w{};
  for (int i = 0; i < n; ++i) w[i] = 1.0;

  double cx = 0.0, cy = 0.0, dx = ref_dx, dy = ref_dy;
  for (int iter = 0; iter < 3; ++iter) {
    double sw = 0.0, sx = 0.0, sy = 0.0;
    for (int i = 0; i < n; ++i) {
      sw += w[i];
      sx += w[i] * px[i];
      sy += w[i] * py[i];
    }
    if (sw <= 1e-9) return out;
    cx = sx / sw;
    cy = sy / sw;

    double sxx = 0.0, sxy = 0.0, syy = 0.0;
    for (int i = 0; i < n; ++i) {
      const double ux = px[i] - cx;
      const double uy = py[i] - cy;
      sxx += w[i] * ux * ux;
      sxy += w[i] * ux * uy;
      syy += w[i] * uy * uy;
    }
    // Analytic principal eigenvector of 2x2 symmetric matrix [[sxx, sxy], [sxy, syy]]
    const double tr = sxx + syy;
    const double diff = sxx - syy;
    const double disc = std::hypot(diff, 2.0 * sxy);
    if (disc <= 1e-9 && tr <= 1e-9) return out;
    const double angle = 0.5 * std::atan2(2.0 * sxy, diff);
    dx = std::cos(angle);
    dy = std::sin(angle);
    if (dx * ref_dx + dy * ref_dy < 0.0) {
      dx = -dx;
      dy = -dy;
    }

    // Update Huber weights from perpendicular residuals
    for (int i = 0; i < n; ++i) {
      const double perp = std::abs((px[i] - cx) * (-dy) + (py[i] - cy) * dx);
      w[i] = (perp <= huber_c) ? 1.0 : (huber_c / perp);
    }
  }

  double sq_sum = 0.0;
  for (int i = 0; i < n; ++i) {
    const double perp = (px[i] - cx) * (-dy) + (py[i] - cy) * dx;
    sq_sum += perp * perp;
  }
  out.valid = true;
  out.cx = cx;
  out.cy = cy;
  out.dx = dx;
  out.dy = dy;
  out.rms = std::sqrt(sq_sum / n);
  return out;
}

}  // namespace detail

/**
 * @brief Extract subpixel light-arm centerline using Method 4 (normal-slice FWHM
 *        grayscale centroids + Huber line fit) with 2 corridor-tightening iterations
 *        and perpendicular offset gating.
 *
 * @param bgr     Source CV_8UC3 BGR image (not copied or modified).
 * @param kpts    SZU 5 keypoints: 0:top, 1:left, 2:point_R, 3:right, 4:bottom.
 * @param is_blue Target rune color (false = red, true = blue).
 * @param cfg     Extractor configuration.
 */
inline ArmCenterlineResult extractArmCenterline2Iter(
    const cv::Mat& bgr,
    const std::array<cv::Point2d, 5>& kpts,
    bool is_blue,
    const ArmCenterlineConfig& cfg = {}) {
  ArmCenterlineResult res;
  if (bgr.empty() || bgr.type() != CV_8UC3) return res;

  const int img_w = bgr.cols;
  const int img_h = bgr.rows;

  const cv::Point2d p_r = kpts[2];
  const cv::Point2d p_armor = 0.25 * (kpts[0] + kpts[1] + kpts[3] + kpts[4]);
  const double vx = p_armor.x - p_r.x;
  const double vy = p_armor.y - p_r.y;
  const double arm_len = std::hypot(vx, vy);
  if (arm_len < 16.0) return res;

  const double ring_diam = 0.5 * (
      std::hypot(kpts[0].x - kpts[4].x, kpts[0].y - kpts[4].y) +
      std::hypot(kpts[1].x - kpts[3].x, kpts[1].y - kpts[3].y));
  if (ring_diam < 6.0) return res;

  const double init_dx = vx / arm_len;
  const double init_dy = vy / arm_len;
  const double s_mid = 0.5 * (cfg.s_start + cfg.s_end);
  const double mid_nn_x = p_r.x + s_mid * vx;
  const double mid_nn_y = p_r.y + s_mid * vy;

  const int n_slices = std::clamp(cfg.num_slices, 4, 16);
  const double ds = (cfg.s_end - cfg.s_start) / static_cast<double>(n_slices - 1);

  // Corridor state updated across 2 iterations: (origin_x, origin_y) at s=s_mid, direction (dx, dy)
  double cur_ox = mid_nn_x;
  double cur_oy = mid_nn_y;
  double cur_dx = init_dx;
  double cur_dy = init_dy;

  detail::Line2D last_line;
  int last_valid = 0;

  for (int iter = 0; iter < 2; ++iter) {
    const double ratio = (iter == 0) ? cfg.half_w_ratio_iter1 : cfg.half_w_ratio_iter2;
    const int half_w = std::clamp(
        static_cast<int>(std::lround(ratio * ring_diam)),
        (iter == 0) ? 7 : 5,
        (iter == 0) ? 28 : 18);

    const double nx = -cur_dy;
    const double ny = cur_dx;

    std::array<double, 16> cx_pts{};
    std::array<double, 16> cy_pts{};
    int cnt = 0;

    std::array<float, 64> vals{};
    const int n_samples = 2 * half_w + 1;

    for (int si = 0; si < n_slices; ++si) {
      const double s = cfg.s_start + si * ds;
      const double along = (s - s_mid) * arm_len;
      const double bx = cur_ox + along * cur_dx;
      const double by = cur_oy + along * cur_dy;

      float min_v = 1e9f;
      float max_v = -1e9f;
      int valid_px = 0;
      for (int k = 0; k < n_samples; ++k) {
        const int t = k - half_w;
        const int ix = static_cast<int>(std::lround(bx + t * nx));
        const int iy = static_cast<int>(std::lround(by + t * ny));
        if (static_cast<unsigned>(ix) >= static_cast<unsigned>(img_w) ||
            static_cast<unsigned>(iy) >= static_cast<unsigned>(img_h)) {
          vals[k] = 0.0f;
          continue;
        }
        const float v = detail::sampleColorResponse(bgr, ix, iy, is_blue);
        vals[k] = v;
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
        ++valid_px;
      }

      if (valid_px < 5) continue;
      const float contrast = max_v - min_v;
      if (contrast < cfg.min_contrast) continue;

      const float thr = min_v + cfg.fwhm_ratio * contrast;
      double sw = 0.0;
      double swt = 0.0;
      for (int k = 0; k < n_samples; ++k) {
        const float w = vals[k] - thr;
        if (w > 0.0f) {
          sw += w;
          swt += w * static_cast<double>(k - half_w);
        }
      }
      if (sw <= 1e-6) continue;
      const double tc = swt / sw;
      cx_pts[cnt] = bx + tc * nx;
      cy_pts[cnt] = by + tc * ny;
      ++cnt;
    }

    if (cnt < cfg.min_valid_slices) {
      return res;
    }

    const detail::Line2D fit = detail::fitLineHuber2D(
        cx_pts.data(), cy_pts.data(), cnt, init_dx, init_dy, cfg.huber_delta_px);
    if (!fit.valid) return res;

    // Re-anchor corridor center at projection of mid_nn onto fitted line
    const double proj = (mid_nn_x - fit.cx) * fit.dx + (mid_nn_y - fit.cy) * fit.dy;
    cur_ox = fit.cx + proj * fit.dx;
    cur_oy = fit.cy + proj * fit.dy;
    cur_dx = fit.dx;
    cur_dy = fit.dy;
    last_line = fit;
    last_valid = cnt;
  }

  // Offset gate: perpendicular distance from NN corridor midpoint to fitted centerline
  const double offset_px = std::abs(
      (mid_nn_x - last_line.cx) * (-last_line.dy) +
      (mid_nn_y - last_line.cy) * last_line.dx);
  const double max_offset_px = std::clamp(cfg.max_offset_ratio * ring_diam, 6.0, 22.0);
  if (offset_px > max_offset_px) {
    res.offset_px = offset_px;
    res.rms_px = last_line.rms;
    res.valid_slices = last_valid;
    return res;
  }

  const double half_span = 0.5 * (cfg.s_end - cfg.s_start) * arm_len;
  res.valid = true;
  res.p1 = cv::Point2d(cur_ox - half_span * cur_dx, cur_oy - half_span * cur_dy);
  res.p2 = cv::Point2d(cur_ox + half_span * cur_dx, cur_oy + half_span * cur_dy);
  res.dir = cv::Point2d(cur_dx, cur_dy);
  res.offset_px = offset_px;
  res.rms_px = last_line.rms;
  res.valid_slices = last_valid;
  return res;
}

struct CenterIntersectResult {
  bool valid = false;
  cv::Point2d center_px{0.0, 0.0};  ///< 2D intersection of >=2 light-arm centerlines (coplanar 9th point!)
  double sin_span = 0.0;            ///< Max pairwise |sin(angle)| between intersecting lines
  double shift_from_r_px = 0.0;     ///< Distance from NN point_R reference (px)
  int num_lines = 0;
};

/**
 * @brief Intersect >= 2 light-arm centerlines in 2D image space via weighted least squares
 *        to obtain the exact coplanar rotation-center projection (zero R-logo protrusion bias!).
 */
inline CenterIntersectResult intersectArmCenterlines2D(
    const std::vector<ArmCenterlineResult>& lines,
    const cv::Point2d& r_ref_px,
    double ring_diam_px) {
  CenterIntersectResult out;
  std::vector<const ArmCenterlineResult*> valid_lines;
  valid_lines.reserve(lines.size());
  for (const auto& l : lines) {
    if (l.valid) valid_lines.push_back(&l);
  }
  const int n = static_cast<int>(valid_lines.size());
  if (n < 2) return out;

  // Check geometric conditioning: require max pairwise |sin(delta_theta)| >= 0.45 (~27..153 deg)
  double max_sin = 0.0;
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      const double s = std::abs(
          valid_lines[i]->dir.x * valid_lines[j]->dir.y -
          valid_lines[i]->dir.y * valid_lines[j]->dir.x);
      if (s > max_sin) max_sin = s;
    }
  }
  if (max_sin < 0.45) return out;

  // Weighted normal equations: (sum w_k n_k n_k^T) u = sum w_k (n_k . p_k) n_k
  double a00 = 0.0, a01 = 0.0, a11 = 0.0;
  double b0 = 0.0, b1 = 0.0;
  for (const auto* l : valid_lines) {
    const double nx = -l->dir.y;
    const double ny = l->dir.x;
    const double w = 1.0 / std::max(0.25, l->rms_px * l->rms_px + 0.25);
    const double c = nx * l->p1.x + ny * l->p1.y;
    a00 += w * nx * nx;
    a01 += w * nx * ny;
    a11 += w * ny * ny;
    b0 += w * c * nx;
    b1 += w * c * ny;
  }
  const double det = a00 * a11 - a01 * a01;
  if (det <= 1e-8) return out;

  const double ux = (a11 * b0 - a01 * b1) / det;
  const double uy = (-a01 * b0 + a00 * b1) / det;
  if (!std::isfinite(ux) || !std::isfinite(uy)) return out;

  // Offset gate against NN point_R (allows full R-logo parallax ~10-25px, rejects wild outliers)
  const double shift_px = std::hypot(ux - r_ref_px.x, uy - r_ref_px.y);
  const double max_shift_px = std::clamp(0.85 * ring_diam_px, 18.0, 48.0);
  if (shift_px > max_shift_px) {
    out.shift_from_r_px = shift_px;
    return out;
  }

  out.valid = true;
  out.center_px = cv::Point2d(ux, uy);
  out.sin_span = max_sin;
  out.shift_from_r_px = shift_px;
  out.num_lines = n;
  return out;
}

}  // namespace vapf_rune
