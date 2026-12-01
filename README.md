# PiPER X 机械臂视觉抓放工程

> 一套可直接复用、可移植的 PiPER X **单臂**工程：相机手眼标定 + 安全运动层 +
> 连续轨迹规划 + 两点抓放演示；可选视觉抓取与 π0.5(VLA) 桥接。

**当前状态（2026-11-30）**：左臂（can0）已在真机验证——两点抓放连续两次成功，
全程只在"夹取/放置"两处停顿；末端重复定位误差 0.2~0.8 mm。

---

## 0. 30 秒上手

```bash
ssh robot                        # mio@<机器人主机>
cd /home/mio/handeye_calibration

# 只读安全检查（不动机械臂）
python3 scripts/robot_check.py

# 双臂实时示教采集（拖动右臂，左臂跟随并录数据）
bash scripts/teleop_collect.sh

# 两点抓放（真机执行；--dry-run 只规划不运动）
python3 scripts/servo_two_point.py --dry-run
python3 scripts/servo_two_point.py --execute --i-understand --record
```

---

## 1. 能做什么

| 能力 | 入口 | 说明 |
|---|---|---|
| 手眼标定 | `scripts/collect.py` → `scripts/calibrate.py` | 相机装在夹爪上，算出相机→法兰外参 |
| 工具偏移标定 | `scripts/calibrate_tool.py` | 法兰→夹爪夹持中心，抓取点换算必需 |
| **两点抓放（主演示）** | `scripts/servo_two_point.py` | 给"抓取位/放置位"两个位姿，自动抓取搬运投放 |
| 连续轨迹运动 | `robot/smooth.py::move_trajectory` | 多途经点圆角过渡，中间不停，只在停靠点停稳 |
| 位置伺服运动 | `move_pose_servo` / `move_joints_servo` | 单次绝对目标，固件内部 IK + 插值 |
| 视觉抓取（可选） | `scripts/auto_grasp.py` | RGB-D 定位方块后自动抓取，含 3 次微调重试 |
| π0.5 / VLA 桥接（可选） | `scripts/pi05_runner.py` | 观测→策略推理→安全执行（需策略服务） |
| 抖动/平滑度诊断 | `tools/` | 200Hz 采样 + 停顿/加速度统计 |
| **双臂实时示教采集** | `scripts/teleop_collect.sh` | ★ 一键：左臂回零 → 跟随右臂 → 分集存数据（[文档](docs/TELEOP_COLLECT.md)） |
| 一臂示教另一臂（离线） | `tools/teach_replay.py` | 录制关节轨迹 → 在另一台同构臂上回放 |

---

## 2. 目录结构

```
handeye_calibration/
├── README.md                  ← 本文件
├── requirements.txt
├── configs/                   ← 所有 YAML
│   ├── arm.yaml               机械臂台账（名字/CAN/说明）
│   ├── robot_control.yaml     运动安全层配置（限速/工作空间/轨迹参数）
│   ├── camera.yaml            相机内参与实测性能
│   ├── calibration.yaml       标定配置
│   ├── vision.yaml            视觉参数
│   ├── tool_offset.yaml       法兰→夹爪中心（标定结果）
│   ├── servo_points.yaml      两点抓放的抓取位/放置位
│   ├── drop_point.yaml        旧视觉流程的投放点（保留兼容）
│   ├── pi05.yaml              π0.5 桥接配置
│   └── collect.yaml           采集配置
├── results/                   ← 标定结果（handeye.yaml / report / validation）
├── robot/                     ← 运动层（核心）
│   ├── control.py             PiperCommander：所有运动入口
│   ├── safety.py              安全限值（最后一道闸门）
│   ├── stream.py              200Hz 采样 / 100Hz 指令流 / 轨迹流
│   ├── smooth.py              位置伺服 + 连续轨迹执行器
│   ├── trajectory.py          路径圆角 + 速度前瞻规划
│   ├── profile.py             速度曲线数学
│   ├── ik.py                  正解/数值 IK（校验用）
│   └── recover.py             限位恢复工具
├── drivers/                   ← 设备驱动
│   ├── orbbec_camera.py       彩色相机（经 C++ 桥接）
│   ├── depth_camera.py        彩色+对齐深度
│   ├── piper_robot.py         只读状态采样
│   └── _piper_x_kin.py        厂商 URDF 正解
├── native/                    ← C++ 桥接与编译（OrbbecSDK v1）
├── vision/                    ← 视觉：几何/检测/棋盘/目标
├── calibration/               ← 手眼求解器（ANDREFF/PARK/TSAI…）
├── acquisition/               ← 标定数据采集（GUI/无头）
├── pi05/                      ← π0.5 观测/动作/客户端桥接
├── scripts/                   ← 核心可执行脚本（见下表）
├── tools/                     ← 诊断与基准工具（不在主路径）
└── docs/                      ← 文档（见第 9 节）
```

### scripts/ 一览（**只保留核心**）

| 脚本 | 用途 |
|---|---|
| `servo_two_point.py` | ★ 两点抓放（主演示），`--capture` 可取当前位姿 |
| `robot_check.py` | 零运动只读检查（换臂/上电第一步） |
| `robot_move_test.py` | 分步运动自检（逐步放开，`--execute --i-understand`） |
| `collect.py` / `calibrate.py` / `validate.py` | 手眼标定三步 |
| `calibrate_tool.py` | 工具偏移标定 |
| `quick_locate.py` | RGB-D 三维定位（被视觉抓取调用） |
| `auto_grasp.py` | 视觉抓取（可选） |
| `pi05_runner.py` | π0.5/VLA 执行桥接（可选） |
| `sync.sh` | 本地↔机器人主机同步 |

### tools/ 一览（诊断，不在主路径）

`jitter_diag.py`（多工况抖动对比）、`jitter_probe.py`（三通道真伪判定）、
`jitter_pulse.py`（巡航段停顿统计）、`joint_servo_test.py`（关节伺服平滑性）、
`motion_smooth_bench.py`（分段 vs 平滑 A/B）、`smooth_selftest.py`（只读自检）、
`refine_calibration.py`（标定鲁棒性）、`rgbd_check.py`（深度对齐验证）、
`teach_replay.py`（**跨臂示教录制/回放**，见 docs/PORTING.md 第 10 节）。

---

## 3. 环境

**机器人主机（<机器人主机IP>）已具备全部依赖**（系统 Python 3.10.12）：
`cv2 4.5.4`、`numpy 1.26.4`、`scipy 1.15.3`、`PyYAML`、`piper-sdk 0.7.0a1`、
OrbbecSDK v1.10.37（`/home/mio/orbbec_v1/sdk/OrbbecSDK_v1.10.37`）。

新电脑请按 [`docs/AI_ONBOARDING.md`](docs/AI_ONBOARDING.md) 安装。

---

## 4. 快速验证（阶梯，别跳步）

```bash
# ① 只读检查：CAN/固件/关节/末端一致性（零 TX）
python3 scripts/robot_check.py

# ② 分步运动自检（每步可中断，默认 dry-run）
python3 scripts/robot_move_test.py --stage 3 --execute --i-understand

# ③ 两点抓放：先规划
python3 scripts/servo_two_point.py --dry-run
#    再执行（会录像到 debug/servo_points/）
python3 scripts/servo_two_point.py --execute --i-understand --record
```

判据：① 全部 OK；② 每步误差 <2mm/1°；③ 终点误差 <1mm，`grasped=True`。

---

## 5. 标定（换臂/换相机/动过相机才需要）

```bash
# 1) 采集 30~40 组（棋盘放桌面，多姿态）
python3 scripts/collect.py --session data/sessions/session_$(date +%Y%m%d_%H%M)
# 2) 求解（ANDREFF 等）并验证
python3 scripts/calibrate.py --session <session_dir> --validate
python3 scripts/validate.py --session <session_dir>
# 3) 工具偏移（法兰→夹爪中心）
python3 scripts/calibrate_tool.py
```

详细流程与判据见 [`docs/CALIBRATION.md`](docs/CALIBRATION.md)。

---

## 6. 两点抓放（主演示）

```bash
# 取点：把机械臂摆到位姿后，打印当前末端位姿
python3 scripts/servo_two_point.py --capture

# 写入 configs/servo_points.yaml 的 grasp / drop，或命令行传
python3 scripts/servo_two_point.py \
  --grasp 383.6,-84.8,144.8,-174.9,-1.5,-90.4 \
  --drop  359.7,196.2,225.4,-159.2,6.9,-86.9 \
  --execute --i-understand --record
```

执行流程（连续轨迹，只在夹取/放置停）：
`张爪 → [连续] 抓取位上方 → 抓取位（停）→ 夹紧 → [连续] 抬升 → 放置位上方 →
放置位（停）→ 张爪 → [连续] 抬升离开`。
`--mode servo` 可切换成旧逐点伺服做对比；`--measure` 输出全程停顿统计。

---

## 7. 可选能力

- **视觉抓取**：`python3 scripts/auto_grasp.py --execute --i-understand --record`
  （先用 `--dry-run` 看规划；依赖 `quick_locate.py` 的物理约束检测）
- **π0.5 / VLA**：先启动 openpi 策略服务（`ws://127.0.0.1:8000`），再
  `python3 scripts/pi05_runner.py --execute --i-understand --mode servo --cycles 8`
  （零样本权重只能验证通路，任务效果需在 PiPER 数据上微调）

---

## 8. 安全红线（不可越过）

1. 速度 ≤30%（默认 5~20%）；越界一律拒绝。
2. 普通运动单次 ≤30mm/5°；位置伺服/连续轨迹走"整路径校验 + 专用上限"。
3. 任何异常（0x04、超时、状态非 NORMAL、跟随偏差超限）立即回待机并抛异常。
4. 只操作**白名单里的 CAN 口**（默认 can0）；换臂先改 `arm.allowed_can`。
5. 相机独占：同一时刻只能一个进程访问；跑完记得停服务释放。

---

## 9. 文档索引

| 文档 | 内容 |
|---|---|
| [`docs/MACHINE_MAP.md`](docs/MACHINE_MAP.md) | **这台电脑上都有什么、谁和谁会打架、什么时候用哪个** |
| [`docs/COLLEAGUE_GUIDE.md`](docs/COLLEAGUE_GUIDE.md) | **同事直接 SSH 上机使用（不用装环境）** |
| [`docs/AI_ONBOARDING.md`](docs/AI_ONBOARDING.md) | **给其他电脑的 Codex/DeepSeek：从零配到跑通** |
| [`docs/PORTING.md`](docs/PORTING.md) | **换一台相同机械臂（含右臂 can1）的完整步骤** |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | 模块职责、数据流、单位约定 |
| [`docs/CALIBRATION.md`](docs/CALIBRATION.md) | 手眼/工具偏移/两点示教与判据 |
| [`docs/ROBOT_CONTROL.md`](docs/ROBOT_CONTROL.md) | 运动层协议、限值、异常处理 |
| [`docs/MOTION_DESIGN_NOTES.md`](docs/MOTION_DESIGN_NOTES.md) | 抖动诊断与连续轨迹设计依据 |
| [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) | 常见问题与处理 |
