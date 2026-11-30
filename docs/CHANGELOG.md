# 整理记录（2026-11-30）

## 目标

仓库从"实验期的工作目录"整理为"**可复用、可移植的精简工程**"：
只保留核心代码 + 配置 + 标定结果 + 7 份文档，旧版本与运行时产物全部归档。

## 数值

| 项 | 整理前 | 整理后 |
|---|---|---|
| 文件数 | 10,416（含 data/debug/Log） | **98** |
| 仓库大小 | 674 MB（远程） | **2.1 MB** |
| 文档 | 14 篇（含过程记录） | **7 篇**（面向使用/移植/AI 上手） |
| 脚本 | 28 个（含一次性实验） | **11 个核心 + 8 个诊断工具** |

## 结构变化

### 保留（核心）

```
robot/      运动层（control/safety/stream/smooth/trajectory/profile/ik/recover）
drivers/    设备驱动（相机/机械臂）
native/     OrbbecSDK 桥接与编译
vision/     视觉（几何/检测/棋盘）
calibration/ 手眼求解器
acquisition/ 标定数据采集
pi05/       π0.5 桥接
configs/    全部配置（新增 arm.yaml 台账）
results/    标定结果（handeye/report/validation/errors）
scripts/    核心脚本（见 README）
tools/      诊断与基准工具（不在主路径）
docs/       7 份文档
```

### 移入 `tools/`（原 scripts 里的诊断脚本）

`jitter_diag.py`、`jitter_probe.py`、`jitter_pulse.py`、`joint_servo_test.py`、
`motion_smooth_bench.py`、`smooth_selftest.py`、`refine_calibration.py`、`rgbd_check.py`

### 删除/归档（远程 `~/archive/handeye_cleanup_20261130/`）

| 内容 | 原因 |
|---|---|
| `data/`（644 MB 标定采集数据） | 标定已完成，原始数据可重采；需要时从归档取 |
| `debug/`（23 MB 视频/图片/JSON） | 历史调试产物 |
| `Log/`（8.7 MB SDK 日志） | 运行日志 |
| `results_all/`、`results_refined/` | 中间标定结果，最终结果在 `results/` |
| `ui/`（标定查看器） | 未使用 |
| 旧文档 12 篇 | 过程记录，已被新文档替代（归档 `docs_old/`） |
| 旧脚本 9 个 | 一次性实验/被替代：`grasp_demo.py`、`recover_block.py`、`locate.py`、`measure_tool.py`、`tool_offset.py`、`teach_drop_point.py`、`preview_live.py`、`probe_motion.py`、`probe_arm_camera.py` |

## 新增能力

1. **CAN 白名单**：`configs/robot_control.yaml: arm.allowed_can`（默认 `[can0]`），
   换右臂（can1）时显式放开，未授权的 CAN 会被拒绝——防止接错臂。
2. **机械臂台账** `configs/arm.yaml`（名字/CAN/夹爪量程/标定提醒）。
3. **7 份面向使用的文档**（见 README 第 9 节），其中：
   - `docs/AI_ONBOARDING.md`：给其他电脑的 Codex/DeepSeek 的配置开发指南
   - `docs/PORTING.md`：换一台相同机械臂（含右臂）的完整步骤
4. **dry-run 种子链修复**：`move_trajectory` 在 dry-run 下按规划路径起点计算 IK 种子，
   多阶段规划不再误报"IK 无解"。

## 验证（整理后）

- `python3 -m compileall .` 通过
- `scripts/robot_check.py`：全部 PASS（零 TX）
- CAN 白名单：`PIPER_CAN=can1` 被正确拒绝
- `scripts/servo_two_point.py --dry-run`：三段连续轨迹路径校验全部通过
- `tools/smooth_selftest.py`：PASS

## 归档位置

远程机器人主机：`/home/mio/archive/handeye_cleanup_20261130/`
（data / debug / Log / results_all / results_refined / ui / docs_old / scripts_old）

需要恢复某个旧脚本或数据时，从该目录取回即可。
