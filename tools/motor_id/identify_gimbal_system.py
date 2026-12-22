#!/usr/bin/env python3
"""Identify closed-loop 2nd-order yaw/pitch plant parameters (K, wn, zeta, delay)
for nx-rune GimbalMpcController from CSV recorded by ./output/gimbal_motor_id.
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class FitResult:
    delay_samples: int
    delay_s: float
    input_gain: float
    wn_rad_s: float
    zeta: float
    accel_bias: float
    theta_rmse_deg: float
    theta_mae_deg: float
    theta_sim_deg: np.ndarray


def load_csv(path: Path, start_s: float | None, end_s: float | None):
    if not path.exists():
        raise SystemExit(f"CSV not found: {path}")

    t_list, dt_list, cmd_list, meas_list = [], [], [], []
    axis_name = None
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                fb_ok = int(float(row.get("feedback_ok", "1")))
                ctrl_ok = int(float(row.get("control_ok", "1")))
                if fb_ok <= 0 or ctrl_ok <= 0:
                    continue
                t = float(row["elapsed_s"])
                if start_s is not None and t < start_s:
                    continue
                if end_s is not None and t > end_s:
                    continue
                dt_s = float(row["loop_dt_ms"]) / 1000.0
                cmd = float(row["command_deg"])
                meas = float(row["measured_deg"])
            except (KeyError, ValueError):
                continue
            if axis_name is None and "axis" in row:
                axis_name = row["axis"].strip().lower()
            t_list.append(t)
            dt_list.append(dt_s)
            cmd_list.append(cmd)
            meas_list.append(meas)

    if len(t_list) < 30:
        raise SystemExit(f"Too few valid excitation samples ({len(t_list)}). Need >= 30.")

    t_arr = np.asarray(t_list, dtype=float)
    dt_arr = np.clip(np.asarray(dt_list, dtype=float), 1e-4, 0.1)
    cmd_arr = np.asarray(cmd_list, dtype=float)
    meas_arr = np.asarray(meas_list, dtype=float)

    if axis_name == "yaw":
        cmd_arr = np.rad2deg(np.unwrap(np.deg2rad(cmd_arr)))
        meas_arr = np.rad2deg(np.unwrap(np.deg2rad(meas_arr)))

    return axis_name or "unknown", t_arr, dt_arr, cmd_arr, meas_arr


def shift_cmd(cmd: np.ndarray, delay_samples: int) -> np.ndarray:
    if delay_samples <= 0:
        return cmd.copy()
    out = np.empty_like(cmd)
    out[:delay_samples] = cmd[0]
    out[delay_samples:] = cmd[:-delay_samples]
    return out


def simulate_second_order(
    cmd_delayed: np.ndarray,
    dt_s: np.ndarray,
    theta0: float,
    omega0: float,
    wn: float,
    zeta: float,
    gain: float,
    bias: float,
) -> np.ndarray:
    n = len(cmd_delayed)
    theta = np.empty(n, dtype=float)
    omega = omega0
    th = theta0
    wn2 = wn * wn
    for k in range(n):
        theta[k] = th
        dt = dt_s[k]
        acc = -2.0 * zeta * wn * omega - wn2 * th + gain * wn2 * cmd_delayed[k] + bias
        th = th + dt * omega + 0.5 * dt * dt * acc
        omega = omega + dt * acc
    return theta


def fit_for_delay(
    t: np.ndarray, dt_s: np.ndarray, cmd: np.ndarray, meas: np.ndarray, delay_samples: int
) -> FitResult | None:
    cmd_d = shift_cmd(cmd, delay_samples)
    # 中心差分估算一阶、二阶导数做线性最小二乘初值：
    # theta_ddot = c0 * theta_dot + c1 * theta + c2 * cmd_d + c3
    omega = np.gradient(meas, t)
    alpha = np.gradient(omega, t)

    # 去掉首尾 3 拍差分边缘噪声
    sl = slice(3, -3)
    X = np.column_stack([omega[sl], meas[sl], cmd_d[sl], np.ones_like(meas[sl])])
    y = alpha[sl]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    c0, c1, c2, c3 = coef

    if c1 >= -1.0 or c2 <= 1.0:
        return None
    wn = float(np.sqrt(-c1))
    zeta = float(max(0.05, -c0 / (2.0 * wn)))
    gain = float(c2 / (-c1))
    bias = float(c3)

    # 坐标微调（纯 numpy，无外部优化库依赖）以最小化开环仿真 RMSE
    best_params = np.array([wn, zeta, gain, bias], dtype=float)
    sim = simulate_second_order(cmd_d, dt_s, meas[0], omega[0], wn, zeta, gain, bias)
    best_rmse = float(np.sqrt(np.mean((sim - meas) ** 2)))

    steps = np.array([max(1.0, 0.1 * wn), 0.05, 0.05, 0.5], dtype=float)
    for _ in range(25):
        improved = False
        for idx in range(4):
            for sign in (-1.0, 1.0):
                cand = best_params.copy()
                cand[idx] += sign * steps[idx]
                if cand[0] < 2.0 or cand[0] > 200.0 or cand[1] < 0.05 or cand[1] > 3.0 or cand[2] < 0.2 or cand[2] > 2.5:
                    continue
                sim_c = simulate_second_order(
                    cmd_d, dt_s, meas[0], omega[0], cand[0], cand[1], cand[2], cand[3]
                )
                rmse_c = float(np.sqrt(np.mean((sim_c - meas) ** 2)))
                if rmse_c + 1e-6 < best_rmse:
                    best_rmse = rmse_c
                    best_params = cand
                    sim = sim_c
                    improved = True
        if not improved:
            steps *= 0.5
            if np.max(steps) < 1e-4:
                break

    mae = float(np.mean(np.abs(sim - meas)))
    mean_dt = float(np.median(dt_s))
    return FitResult(
        delay_samples=delay_samples,
        delay_s=delay_samples * mean_dt,
        input_gain=float(best_params[2]),
        wn_rad_s=float(best_params[0]),
        zeta=float(best_params[1]),
        accel_bias=float(best_params[3]),
        theta_rmse_deg=best_rmse,
        theta_mae_deg=mae,
        theta_sim_deg=sim,
    )


def main():
    parser = argparse.ArgumentParser(description="Identify yaw/pitch 2nd-order MPC plant parameters.")
    parser.add_argument("input", type=Path, help="Path to CSV generated by gimbal_motor_id")
    parser.add_argument("--max-delay", type=int, default=8, help="Max input delay samples to search (default: 8)")
    parser.add_argument("--start", type=float, default=None, help="Optional crop start elapsed_s")
    parser.add_argument("--end", type=float, default=None, help="Optional crop end elapsed_s")
    parser.add_argument("--save-plot", type=Path, default=None, help="Optional PNG path to save comparison plot")
    args = parser.parse_args()

    axis, t, dt_s, cmd, meas = load_csv(args.input, args.start, args.end)
    best: FitResult | None = None
    for d in range(0, max(0, args.max_delay) + 1):
        res = fit_for_delay(t, dt_s, cmd, meas, d)
        if res is not None and (best is None or res.theta_rmse_deg < best.theta_rmse_deg):
            best = res

    if best is None:
        raise SystemExit("Failed to fit a stable second-order model. Check CAN feedback and excitation amplitude.")

    print(f"=== Identification Result ({axis.upper()}) ===")
    print(f"Samples        : {len(t)} (median dt = {np.median(dt_s)*1000:.2f} ms)")
    print(f"Delay          : {best.delay_samples} samples ({best.delay_s*1000:.1f} ms)")
    print(f"input_gain (K) : {best.input_gain:.6f}")
    print(f"wn_rad_s       : {best.wn_rad_s:.6f} rad/s")
    print(f"zeta           : {best.zeta:.6f}")
    print(f"Fit RMSE / MAE : {best.theta_rmse_deg:.3f} deg / {best.theta_mae_deg:.3f} deg")
    print("\n可直接粘贴到 config/gimbal_mpc.json 对应轴的 plant 字段：")
    plant_json = {
        "input_gain": round(best.input_gain, 6),
        "wn_rad_s": round(best.wn_rad_s, 6),
        "zeta": round(best.zeta, 6),
        "input_lag_s": round(best.delay_s, 4),
    }
    print(json.dumps({"plant": plant_json}, indent=2))

    if args.save_plot is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(10, 4))
        plt.plot(t, cmd, label="command_deg", alpha=0.6)
        plt.plot(t, meas, label="measured_deg", linewidth=1.5)
        plt.plot(t, best.theta_sim_deg, "--", label=f"2nd-order fit (RMSE={best.theta_rmse_deg:.2f} deg)")
        plt.xlabel("elapsed_s")
        plt.ylabel(f"{axis} (deg)")
        plt.title(f"{axis.upper()} System ID: K={best.input_gain:.3f}, wn={best.wn_rad_s:.2f}, zeta={best.zeta:.3f}")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        args.save_plot.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(args.save_plot, dpi=150)
        print(f"Saved plot -> {args.save_plot}")


if __name__ == "__main__":
    main()
