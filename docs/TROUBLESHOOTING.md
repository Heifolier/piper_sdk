# 常见问题与处理（Troubleshooting）

> 按"现象 → 原因 → 处理"组织。先看现象表，再看详细说明。

---

## 1. 现象速查表

| 现象 | 最可能原因 | 处理 |
|---|---|---|
| `arm_status=0x04`（目标角超限） | 目标位姿超出关节软限位/工作空间 | `enable()` 会自动清；检查目标与路径，别硬试 |
| `arm_status=0x02`（无解）/ `0x03`（奇异） | 目标不可达或经过奇异点 | 换姿态/加中间点绕开 |
| 所有运动指令被忽略 | 机械臂处于**示教模式(0x02)** | `enable()` 会自动切 CAN；或手动 `MotionCtrl_1(0,0,0)` + `MotionCtrl_2(0x01,mode,5,0)` |
| `CAN 接口 'canX' 不在白名单` | 没放开该 CAN 口 | 改 `configs/robot_control.yaml: arm.allowed_can`，或 `PIPER_CAN=can1` |
| `can0` 起不来 | bitrate/接口名不对 | `sudo ip link set can0 up type can bitrate 1000000` |
| 相机打不开 / 取帧超时 | 相机被别的进程占用 | `pkill -f orbbec_`；确认没有服务在跑；等 1~2 秒再开 |
| `平滑路径第 N 点 IK 无解` | 路径不可达，或数值 IK 与固件约 2° 系统差 | 已放宽到 2.5°；仍失败说明路径真不可达 → 换路径/加中间点 |
| `跟随偏差过大 ... 回待机` | 规划速度/加速度超过固件能力 | 降 `--speed`；或调小 `motion.plan` 的 `a_max_mm_s2` / `w_max_deg_s` |
| 抓取 `grasped=False` | 夹爪没夹到物体 | 重新 `--capture` 取抓取位；检查物体是否被移动 |
| 投放落在箱外 | 放置位/箱子位置变了 | 重新示教放置位；固定纸箱或贴标记 |
| 运动"一顿一顿" | 用了逐点位置伺服模式 | 用 `--mode traj`（默认，连续轨迹）；或看 `docs/MOTION_DESIGN_NOTES.md` |
| 视频/录像很慢、时长对不上 | 录制是按帧写的，实际执行更快 | 属正常慢放；`--record` 录的是腕部相机帧 |
| π0.5 推理很慢（>10s） | 首次推理 JIT 冷启动 | 第 2 次起 ~130ms；客户端需关 keepalive（已处理） |
| 夹爪闭合后开口不为 0 | 夹到物体（正常）或堵转判定 | `grasped=True` 且开口>3mm 说明夹到东西 |
| 左右臂接错 | 两个 CAN 都上电 | 立即断电检查；白名单会拒绝未授权的 CAN |

---

## 2. 详细说明

### 2.1 `0x04` 目标角超限（最常见）

**现象**：运动中途/准备运动时报 `arm_status=0x04（非 NORMAL），禁止运动`。

**原因**：固件拒绝目标（关节角超限或工作空间外），锁存后所有运动被拒。

**处理**：

```python
# 正确做法：让 enable 清锁存（会发一次限位内的 JointCtrl）
arm.enable()          # 自动退出示教 + 清 0x04
arm.hold(seconds=0.5, speed=10)
```

若反复出现：说明**路径**本身有问题（姿态太极限），要改目标/加中间点，而不是反复重试。

### 2.2 示教模式（0x02）

**现象**：`ctrl_mode=2`，所有运动命令无效、夹爪也不动。

**原因**：机械臂被切到拖动示教。

**处理**：`PiperCommander.enable()` 内置自动退出（`MotionCtrl_1(0,0,0)` +
`MotionCtrl_2(0x01, move_mode, 5, 0)`，速度必须 ≥1）。退出瞬间会有一次零位移保持。

### 2.3 相机独占

Orbbec 相机同一时刻只能被一个进程打开（SDK 内部走 libusb，`/dev/video*` 可能消失是正常的）。

```bash
pkill -f orbbec_            # 清残留
sleep 1
# 再开
```

### 2.4 IK 校验误报

数值 IK 用厂商 URDF 正解，与固件有约 **1.5~2°** 系统性偏差。校验已改为：
中间点 2.5°、终点 2.0°、6 个初值、链式种子（上一段解作为下一段种子）。

如果仍报无解：先用 `--dry-run` 确认，再考虑
① 加中间点绕开；② 换起始姿态；③ 检查目标是否真的可达（手动拖过去试试）。

### 2.5 跟随偏差中止

**现象**：`跟随偏差过大：xx mm/xx ° 持续 0.5s → 回待机`。

**原因**：规划速度超过固件真实能力（尤其大角度回转时）。

**处理**：
- 降速度：`--speed 15`（默认 20）
- 或调 `configs/robot_control.yaml`：`motion.plan.a_max_mm_s2`、`w_max_deg_s`
- 自适应时间轴会自动放慢；若仍触发说明超得太多

### 2.6 抓取不稳定

| 检查项 | 方法 |
|---|---|
| 抓取位是否正确 | `--capture` 重新取点（在"夹住物体"的位姿读） |
| 物体是否被移动 | 摄像头看一眼；重新摆放后重取点 |
| 夹紧力是否够 | `configs/servo_points.yaml: grip_effort`（默认 900） |
| 夹爪是否打滑 | 开口变小时看 `grasped` 与开口值；泡沫/光滑表面可换更大 effort |

### 2.7 相机帧率只有 12.5 fps

实际出帧由 USB 带宽决定（本机 USB2.0）：硬件支持 30fps，但 RGB-D 双流实测
12.5 fps（80ms/帧，抖动极小）。若应用需要更高帧率：
- 改用彩色单流（`drivers/orbbec_camera.py`），或
- 换 USB3 口/线缆，或
- 降低分辨率。

### 2.8 服务/端口占用

| 端口 | 服务 | 停用 |
|---|---|---|
| 8000 | openpi 策略服务 | `kill <pid>`（`ss -tlnp | grep 8000`） |
| 18710 | 真机 benchmark 服务 | `bash work/zs_stack/start_piper_bench.sh stop` |
| 18902 | RynnBrain grounding | `bash work/zs_stack/start_rynn.sh stop` |

### 2.9 机械臂停在奇怪姿态

用 `robot/recover.py` 的 `recover_joint_limits(arm, speed=5)` 把关节夹回限位内；
再 `move_joints_servo` 回基准位（一次下发，固件自己插值）。

### 2.10 紧急停止

物理急停后 `arm_status=0x01`。确认现场安全后：

```python
p.MotionCtrl_1(0x02, 0x00, 0x00)   # 急停恢复（连续发 3~5 次）
```

然后 `robot_check.py` 确认 NORMAL，再继续。
