# 机械臂安全约束（2026-12-04 事故复盘与加固）

> 现场事故：机械臂两次在高位**掉到桌面**，夹爪还曾插进棋盘纸撞出窟窿。
> 本文记录根因与当前防护，任何运动脚本必须遵守。

## 1. 事故根因

| # | 根因 | 说明 |
|---|---|---|
| 1 | **把"回待机(standby)"当成安全停车** | `standby()` 发送 `MotionCtrl_2(ctrl_mode=0x00)`，等于**电机失能**；PiPER 在重力负载下会直接落下 |
| 2 | 多处代码在异常/退出路径调用 standby | `_abort()`、`close(standby=True)`、`recover_joint_limits()` 失败分支、SenseNova 框架 `_safe_standby()`、`robot_ops` 每条命令末尾 |
| 3 | 安全层只校验法兰、不校验工具 | 工作空间 z 下限 20mm，但夹爪长 109mm → 夹爪可到 -90mm，直接插进桌面/棋盘 |
| 4 | j4/j5 软限位被放宽到 ±165° | 现场硬件实测 ±90°，越界即 `0x04` 锁定（锁定后软件无法运动） |
| 5 | 误用其它机器的标定文件 | 会把位姿算错，可能撞桌 |

## 2. 现在的强制规则

1. **禁止用 standby() 做停车**。异常停车 = 停指令流 + 把当前实测位姿作为零速目标重新下发（保持使能）。
2. `PiperCommander.close()` 默认 `standby=False`；只有人工确认机械臂已低位/被支撑时才允许 `standby=True`。
3. **TCP 防撞**：`robot/safety.py` 按目标姿态把工具偏移 `tcp_offset_mm=[-22.3,33.2,109.2]` 旋转到基座系，
   要求夹爪中心 `z ≥ tcp_clearance_mm(5mm)`；该检查在 `check_pose_target()` 与 `in_workspace()` 中都有，
   因此**位置伺服与平滑轨迹的每个采样点都会被校验**。
4. 工作空间盒：`z ∈ [110, 560]mm`（法兰），x/y ∈ ±550mm。
5. 关节软限位：j1 ±150、j2 0~180、j3 -170~0、**j4/j5 ±89**、j6 ±180。
6. `load_handeye()` 校验标定文件的会话路径属于当前机器，跨机器直接报错（`PIPER_ALLOW_ALLOW...`
   见 `PIPER_ALLOW_FOREIGN_CALIB=1`，仅调试用）。
7. 恢复低姿态时如被 TCP 护栏挡住，可临时 `PIPER_BYPASS_TCP_GUARD=1`（仅在人工确认现场安全时）。

## 3. 跑任何运动前的检查清单

- [ ] 机械臂不在示教模式（`ctrl_mode=0x01`）
- [ ] `python3 tools/preflight.py` 通过（使能/夹爪/检测）
- [ ] 目标位姿的 TCP z > 5mm、法兰 z > 110mm
- [ ] 现场人员确认空间内无遮挡
