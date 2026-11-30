# 给 AI 助手（Codex / DeepSeek / 其他）的快速开发指南

> 目标读者：**另一台电脑上的 AI 编程助手**。你要在最短时间内把这套 PiPER X
> 机械臂工程跑起来、能改、能验证。本文按"读什么 → 装什么 → 验什么 → 改哪里"
> 组织，全部命令可直接复制。

---

## 0. 先读这 4 个文件（约 30 分钟）

| 顺序 | 文件 | 目的 |
|---|---|---|
| 1 | `README.md` | 全局：能做什么、目录结构、脚本清单 |
| 2 | `docs/ARCHITECTURE.md` | 模块职责与数据流（**先建立地图再动手**） |
| 3 | `docs/ROBOT_CONTROL.md` | 运动协议/限值/异常处理（安全底线） |
| 4 | `docs/TROUBLESHOOTING.md` | 已知坑，避免重复踩 |

**千万不要**先改代码再读文档：这套工程的坑都在"模式切换/限位/相机独占/校验规则"上。

---

## 1. 环境准备（新电脑）

### 1.1 系统与 Python

```bash
sudo apt update
sudo apt install -y python3 python3-pip python3-opencv python3-numpy \
                    python3-scipy python3-yaml can-utils git rsync
python3 -V            # 参考环境：3.10.12（3.8~3.11 均可）
```

> 用 apt 的 `python3-opencv`，不要 pip 装 opencv：需要 `findChessboardCornersSB`
> 和 `calibrateHandEye`（contrib），apt 版自带。

### 1.2 机械臂 SDK

```bash
pip3 install piper-sdk         # 参考版本 0.7.0a1
python3 -c "import piper_sdk; print('piper_sdk ok')"
```

### 1.3 相机（Orbbec DaBai DC1）

OrbbecSDK v1 只有 C/C++ 接口，本工程用 `native/orbbec_bridge.cpp` 桥接成进程内取帧：

```bash
# 1) 下载 OrbbecSDK v1.10.37 到 /home/<user>/orbbec_v1/sdk/OrbbecSDK_v1.10.37
# 2) 编译桥接（需要 g++ >= 11 与 libopencv-dev）
cd native && bash build.sh && bash build_depth.sh
# 3) 自检：能取到 640x480 帧即通过
python3 -m drivers.orbbec_camera --check
```

### 1.4 CAN（PiPER 走 CAN）

```bash
# 1Mbps，接口名必须与配置一致（默认 can0）
sudo ip link set can0 up type can bitrate 1000000
ip -details link show can0 | head -3      # 期望 state ERROR-ACTIVE
```

### 1.5 拉取工程

```bash
git clone <仓库> handeye_calibration   # 或从现有机器 rsync 整个目录
cd handeye_calibration
python3 -c "import numpy, cv2, yaml, scipy; print('deps ok')"
```

---

## 2. 验证阶梯（**必须按顺序，每步有判据**）

| 步骤 | 命令 | 判据 |
|---|---|---|
| 1 依赖 | `python3 -c "import numpy,cv2,yaml,scipy,piper_sdk"` | 无报错 |
| 2 CAN | `candump -n 1 can0` | 有帧（PiPER 200Hz 广播） |
| 3 只读检查 | `python3 scripts/robot_check.py` | 关节/末端一致、`arm_status=NORMAL` |
| 4 相机 | `python3 -c "from drivers.depth_camera import DepthCamera; c=DepthCamera(640,480,30); c.start(); print(c.read()[0].shape); c.stop()"` | `(480,640,3)` |
| 5 标定文件 | `ls results/handeye.yaml configs/tool_offset.yaml configs/servo_points.yaml` | 三个文件存在且非占位 |
| 6 运动自检 | `python3 scripts/robot_move_test.py --stage 3 --execute --i-understand` | 每步 <2mm/1° |
| 7 抓放规划 | `python3 scripts/servo_two_point.py --dry-run` | 路径校验通过 |
| 8 真机抓放 | `python3 scripts/servo_two_point.py --execute --i-understand --record` | `grasped=True`、方块入箱 |

**任何一步失败就停下修，不要带着问题往下走。**

---

## 3. 代码地图（改哪里）

| 你想改 | 改这个文件 | 注意 |
|---|---|---|
| 速度/限位/安全阈值 | `configs/robot_control.yaml` | 速度硬上限 30%，不要改代码绕过 |
| 运动方式（伺服/轨迹） | `robot/smooth.py` | 入口 `move_pose_servo` / `move_trajectory` |
| 连续轨迹圆角/加速度 | `configs/robot_control.yaml` 的 `motion.plan` | 改完先 `--dry-run` |
| 抓取位/放置位 | `configs/servo_points.yaml` | 用 `--capture` 取点 |
| 相机内参 | 设备自动读取，`configs/camera.yaml` 只是留档 | 换相机/分辨率后重跑 `drivers.orbbec_camera --check` |
| 视觉检测参数 | `configs/vision.yaml` | 物理约束在 `scripts/quick_locate.py` |
| CAN 接口（换右臂） | `configs/robot_control.yaml: arm.allowed_can` | 或 `PIPER_CAN=can1`；换臂必须重标定 |
| 标定文件位置 | `results/handeye.yaml`、`configs/tool_offset.yaml` | 跟臂走，换臂要换文件 |

### 运动入口速查（都经 `robot/control.py::PiperCommander`）

```python
from robot import PiperCommander
with PiperCommander(config="configs/robot_control.yaml", can="can0") as arm:
    arm.connect(); arm.enable(); arm.hold(seconds=0.5, speed=10)
    arm.move_pose_servo(x, y, z, rx, ry, rz, speed_percent=20)   # 位置伺服（推荐）
    arm.move_joints_servo([j1..j6], speed_percent=20)            # 关节伺服（大角度回转）
    arm.move_trajectory([Waypoint(...), ...], speed_percent=20)  # 连续轨迹（中间不停）
    arm.gripper(65.0); arm.grasp_close(effort=900)               # 夹爪
    arm.standby()
```

---

## 4. 常用命令速查

```bash
# 只读
python3 scripts/robot_check.py
python3 scripts/servo_two_point.py --capture          # 打印当前末端位姿（取点）
python3 tools/smooth_selftest.py                      # 运动规划只读自检

# 运动（都要 --execute --i-understand）
python3 scripts/robot_move_test.py --stage 3 --execute --i-understand
python3 scripts/servo_two_point.py --dry-run
python3 scripts/servo_two_point.py --execute --i-understand --record

# 标定
python3 scripts/collect.py --session data/sessions/session_$(date +%Y%m%d_%H%M)
python3 scripts/calibrate.py --session <dir> --validate
python3 scripts/calibrate_tool.py

# 诊断
python3 tools/jitter_pulse.py --distance-mm 60
python3 tools/joint_servo_test.py
python3 tools/motion_smooth_bench.py --distance-mm 100
```

---

## 5. 调试技巧（重要）

1. **先 dry-run 再真机**：所有运动脚本都支持 `--dry-run`，它做"整路径校验"但不运动。
2. **安全层会拒绝可疑指令**：超限/超速/工作空间外/状态异常都会抛 `MotionSafetyError`，
   这是**预期行为**，不要为了跑通去注释掉。
3. **看数据不看感觉**：`tools/jitter_pulse.py` 与 `--measure` 能给出"停顿次数/速度变异"。
4. **每次真机运动都录像**：`--record` 会把腕部相机画面存到 `debug/servo_points/*.mp4`。
5. **0x04 是固件限位锁存**：`enable()` 会自动清；反复出现说明目标超出关节限位，
   要看轨迹而不是硬试。
6. **相机独占**：同一个相机同一时刻只能一个进程用；`pkill -f orbbec_` 可清理残留。
7. **日志**：真机执行会打印每段耗时/位移/终点误差；把日志贴进 issue 比截图有用。

---

## 6. 失败模式与处理

| 现象 | 原因 | 处理 |
|---|---|---|
| `CAN 接口 ... 不在白名单` | 想用 can1 但没放开 | 改 `arm.allowed_can: [can1]` 或 `PIPER_CAN=can1` |
| `arm_status=0x04` | 目标超关节限位 | `enable()` 自动清；检查轨迹/姿态 |
| 报 `机械臂 arm_status=0x02/0x03` | 无解/奇异 | 换起点或分段靠近，别硬走直线 |
| `平滑路径第 N 点 IK 无解` | 数值 IK 与固件有约 2° 系统差 | 已放宽到 2.5°；仍失败说明路径真的不可达，换路径 |
| `跟随偏差过大` | 规划速度超过固件能力 | 降 `--speed`，或降 `motion.plan` 的速度/加速度 |
| `相机/设备忙` | 别的进程占用 | `pkill -f orbbec_`，检查是否有服务在跑 |
| `grasped=False` | 夹爪没夹到 | 检查抓取位、物体是否被移动；`--capture` 重新取点 |
| 运动"一顿一顿" | 用了逐点模式 | 用 `--mode traj`（连续轨迹，默认） |

---

## 7. 交付标准（做到这些才算"跑通"）

- [ ] `robot_check.py` 全绿
- [ ] `servo_two_point.py --dry-run` 路径校验通过
- [ ] 真机连续两次抓放成功（`grasped=True` + 视觉确认入箱）
- [ ] 有录像与 JSON 记录（`debug/servo_points/`）
- [ ] 改动只落在 `configs/` 或明确模块，安全层参数没被绕过

---

## 8. 不要做的事

1. 不要注释/绕过 `robot/safety.py` 的检查来"先跑通"。
2. 不要同时连左右臂（会撞）；一次只操作白名单里的一个 CAN 口。
3. 不要在相机被占用时强杀进程后立即重开（等 1~2 秒）。
4. 不要用旧标定文件操作新臂（结果会差几厘米）。
5. 不要把 `--execute` 当成默认：真机运动必须显式 `--i-understand`。
