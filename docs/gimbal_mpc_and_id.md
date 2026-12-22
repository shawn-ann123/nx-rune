# nx-rune 云台双轴 MPC 与电机参数辨识使用说明

## 1. 功能概述

针对 40 fps 视觉识别与 100 Hz CAN 控制频率不匹配、预测噪声引起的云台抖动问题，`nx-rune` 新增了基于 `TinyMPC` 的 **100 Hz Yaw / Pitch 双轴二阶位置命令 MPC**（[GimbalMpcController.hpp](../src/core/algorithm/gimbal_mpc/include/GimbalMpcController.hpp)），直接挂载在 [CanSendEncoder.cpp](../src/app_plugin/send_encoder/src/CanSendEncoder.cpp) 的 100 Hz 定时发送闭环内。

### 双模式状态机
* **`SMOOTH_TRACK`（连续平滑跟踪）**：同一目标连续跟踪期间，使用高 `delta_r`、小 `max_lead_deg` 的稳态权重，结合前瞻参考轨迹平滑下发角度，消除 40 fps 阶跃毛刺、保护电机。
* **`FAST_SWITCH`（轻微限速的快权重 MPC）**：当决策层确认切换目标（`target_switch_seq` 递增）、`found` 由 `0→1`、断流重捕或单步目标跳变超门限时，自动切到高 `track_q`、低 `delta_r`、放宽 `max_lead_deg` 且**保留 `max_rate_deg_s` 限速**的快权重 MPC，快速到位又不产生电流冲击；误差进入 `settle_error_deg` 连续 `settle_confirm_steps` 拍（或超 `max_fast_switch_s`）后自动切回 `SMOOTH_TRACK`。
* **`HOLD`（失锁保护）**：无目标时保持 `CanSendEncoder` 原有安全帧逻辑并重置 MPC 内部状态。

---

## 2. 配置文件说明（`config/gimbal_mpc.json`）

位置：[config/gimbal_mpc.json](../config/gimbal_mpc.json)，与 `config/can.json` 的 `send.period_ms = 10`（100 Hz）保持一致。

* `gimbal_mpc.enabled`：总开关（`1` 开启，`0` 直通原始角度）。
* `gimbal_mpc.dt_s`：控制步长，保持 `0.01`（100 Hz）。
* `yaw` / `pitch` 下各自包含：
  * `enabled`：单轴独立开关（当前 Yaw、Pitch 均默认开启）。
  * `plant`：闭环二阶模型参数 `input_gain` ($K$)、`wn_rad_s` ($\omega_n$)、`zeta` ($\zeta$)、`input_lag_s`（等效纯延迟秒数）。
    * Yaw 已预填实车辨识值（`K=0.947152, wn=49.832588, zeta=0.534690`）；
    * Pitch 为保守默认初值（`K=1.0, wn=32.0, zeta=0.75`），**建议实车按第 3 节实测后替换**。
  * `smooth` / `fast_switch`：平滑态与快切态两套独立权重与限速（`track_q`、`command_q`、`delta_r`、`max_rate_deg_s`、`max_lead_deg`）。

---

## 3. Yaw / Pitch 电机参数测量程序使用说明

编译 `nx-rune`（`./build.sh`）后会自动生成测参可执行程序：`output/gimbal_motor_id`，配套离线拟合脚本位于 `tools/motor_id/identify_gimbal_system.py`。

### 3.1 安全注意事项
1. **务必先关闭主程序 `app`**，避免两个进程同时向 `can0` 发送 `0x100`。
2. 确保已执行 `./setup_can.sh` 且下位机处于可接收云台位置指令的状态；**测参程序始终发送 `shoot_mode = 0`（绝对不会发射弹丸）**，并把启动瞬间读到的当前云台角度作为中心点，在安全限位内往复激励。
3. 测 **Pitch** 前请确认云台机械上下限位，建议首次用较小幅值（如 `--amp 5 --min -20 --max 20`）；随时可按 `Ctrl+C` 立即回中并释放云台接管。

### 3.2 第一步：采集实车响应数据（100 Hz）

#### 测量 Yaw 轴：
```bash
cd /home/shawn/桌面/rm/日志/nx-rune
./output/gimbal_motor_id \
  --axis yaw \
  --wave multisine \
  --can can0 \
  --hz 100 \
  --warmup 1.0 \
  --duration 12 \
  --amp 12 \
  --period 1.0 \
  --out logs/motor_id_yaw.csv
```

#### 测量 Pitch 轴：
```bash
cd /home/shawn/桌面/rm/日志/nx-rune
./output/gimbal_motor_id \
  --axis pitch \
  --wave multisine \
  --can can0 \
  --hz 100 \
  --warmup 1.0 \
  --duration 12 \
  --amp 6 \
  --min -20 --max 20 \
  --period 1.0 \
  --out logs/motor_id_pitch.csv
```

> 可选波形：`--wave multisine`（默认，多频正弦叠加，辨识 $\omega_n/\zeta/K/\text{delay}$ 最准确）、`sine`、`step`、`sawtooth`。

### 3.3 第二步：离线拟合二阶模型参数

```bash
# 拟合 Yaw
python3 tools/motor_id/identify_gimbal_system.py logs/motor_id_yaw.csv \
  --save-plot logs/motor_id_yaw_fit.png

# 拟合 Pitch
python3 tools/motor_id/identify_gimbal_system.py logs/motor_id_pitch.csv \
  --save-plot logs/motor_id_pitch_fit.png
```

脚本会在终端输出拟合精度（RMSE / MAE）以及可直接粘贴进 `config/gimbal_mpc.json` 对应轴 `plant` 字段的 JSON：
```json
{
  "plant": {
    "input_gain": 0.947152,
    "wn_rad_s": 49.832588,
    "zeta": 0.53469,
    "input_lag_s": 0.0
  }
}
```
一般拟合 `RMSE < 0.8°` 即说明模型准确可靠；将结果填回 `config/gimbal_mpc.json` 后重启主程序即可生效。

---

## 4. 现场调参速查

| 现象 | 调整建议 |
| --- | --- |
| 连续跟踪时仍有细微高频抖动 | 适当增大对应轴 `smooth.delta_r`（如 `25000 → 40000`），或略降 `smooth.max_lead_deg` |
| 连续跟踪时明显滞后于大符加速段 | 适当增大 `smooth.track_q` 或减小 `smooth.delta_r`，检查 `plant.wn_rad_s` 与 `input_gain` 是否偏大/偏小 |
| 换叶/重捕时甩头偏慢 | 增大 `fast_switch.max_rate_deg_s`、减小 `fast_switch.delta_r` 或增大 `fast_switch.max_lead_deg` |
| 换叶时电机瞬间冲击过大 | 减小 `fast_switch.max_rate_deg_s`（如 `540 → 360`）或增大 `fast_switch.delta_r` |
| 需要临时对比直通效果 | 将 `gimbal_mpc.enabled` 或单轴 `enabled` 设为 `0` 即可一键旁路 |
