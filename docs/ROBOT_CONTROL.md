# 机械臂安全运动控制层（左臂 can0，PiPER X）

> 真机实测环境：PiPER X 左臂 `can0`、固件 `S-V1.9-1`、`piper-sdk 0.7.0a1`、系统 python3.10。
> 右臂 `can1` 不接入、不控制。本文所有数值均为 2026-11-26 真机实测。
> 标定结果（`E_T_C`）见 `docs/CALIBRATION_RESULT.md`；本层不修改相机/标定/固件参数。

## 1. 文件与接口

| 文件 | 作用 |
|---|---|
| `robot/control.py` | `PiperCommander`：对外命令接口（connect/enable/hold/move_pose/move_joints/gripper/standby） |
| `robot/safety.py` | `SafetyLimits`：工作空间盒 / 关节软限位 / 单步增量 / 速度 / 超时 / 状态就绪 / 指令频率（发送前强制闸门） |
| `robot/stream.py` | `Sampler`（200Hz 只读采样）、`MotionStream`（100Hz 指令流）、到位等待（`wait_pose/joints/gripper`） |
| `robot/ik.py` | piper_x URDF 正解（只读复用 `drivers/_piper_x_kin.py`）、位姿误差、数值 IK 离线校核 |
| `robot/recover.py` | 示教拖出限位（`arm_status=0x04`）后的 MOVE J 安全恢复 |
| `scripts/robot_check.py` | 阶段1 零运动只读检查（零 TX） |
| `scripts/robot_move_test.py` | 阶段2/3/4 分步测试（默认 dry-run） |
| `configs/robot_control.yaml` | 全部限值/阈值/速度/超时/夹爪参数 |

### 单位约定

| 量 | 单位 | 说明 |
|---|---|---|
| 位置 | mm | 基座系（base） |
| 姿态 RPY | deg | ZYX 内旋 `R = Rz(rz)·Ry(ry)·Rx(rx)`，与反馈一致 |
| 关节角 | deg | 6 轴绝对角 |
| 速度 | % | `move_spd_rate_ctrl`，1~30（硬上限 30） |
| 夹爪 | mm | 开口，0~70（固件配置行程 100，按小夹爪 70 保守） |
| 超时/时间 | s | |

### 命令接口（抓取编排直接用）

```python
from robot import PiperCommander, recover_joint_limits

with PiperCommander(config="configs/robot_control.yaml", can="can0") as arm:  # 退出自动 standby
    st = arm.read_state()        # ArmState：joints_deg / pose() / gripper_mm / ctrl_mode / arm_status ...
    arm.status()                 # dict：模式名、关节、位姿、夹爪、安全限值摘要
    arm.enable()                 # EnablePiper() 轮询到反馈全 True
    arm.standby()                # MotionCtrl_2(0x00,...)，幂等
    arm.set_mode(move_mode=0x00, speed=5)          # 0x00 MOVE P / 0x01 MOVE J
    arm.hold(reference=None, seconds=1.5, speed=5) # 切 CAN + 零位移保持（阶段2）
    arm.move_pose(x, y, z, rx, ry, rz, speed_percent=10, timeout_s=20)   # EndPoseCtrl + 等到位
    arm.move_joints(joints_deg, speed=5, timeout_s=20)                   # JointCtrl + 等到位
    arm.gripper(open_mm=70, effort=500)            # effort 单位 0.001N·m
    arm.open_gripper() / arm.half_gripper() / arm.gripper_close()
    arm.set_home_pose(pose) / arm.return_home()
    recover_joint_limits(arm, speed=5)             # 0x04/拖出限位后的恢复
```

- `move_pose` / `move_joints` / `gripper` / `hold` 都是**阻塞等到位**，返回 dict 含
  `error_mm`、`error_deg`（或 `max_joint_error_deg`）、`elapsed_s`、`delta_mm` 等。
- 越界/超速/超时/状态异常：**发送前一帧都不发**，直接抛 `MotionSafetyError`。
- 运行中异常：自动 `MotionCtrl_2(0x00)` 回待机 + 抛异常 + 锁定后续运动（`reset_abort()` 解除）。
- `dry_run=True`：只读连接（`ConnectPort(piper_init=False)`，零 TX）读真实状态，写指令只打印。

## 2. 使能 / 模式切换协议（真机验证安全，无跳变）

```text
ConnectPort(piper_init=False)                  # 连接期零 TX，只被动收 200Hz 反馈
EnablePiper() 轮询 → GetArmEnableStatus() 全 True
MotionCtrl_2(ctrl_mode=0x01, move_mode=0x00, move_spd_rate_ctrl=5, is_mit_mode=0x00)
立即以【实测当前位姿】作为首个 EndPoseCtrl 目标，并按 100Hz 连续发送
```

- 关键：**首个 EndPoseCtrl 必须是当前实测位姿**（零位移），且与模式指令时间上紧挨；
  指令流每 100ms 重发一次 `MotionCtrl_2` 心跳 + 每 10ms 重发目标帧（EndPoseCtrl 每次 3 帧）。
- 实测阶段2：使能后零位移保持 1.5s，**Δpos=0.000mm / Δrot=0.000°**，`arm_status=NORMAL`。
- 不允许的接口：`ResetPiper()/MotionCtrl_1(0x01 急停)`、`DisableArm()`、任何固件参数设置
  （碰撞防护等级保持 0 未改）、`can1` 相关操作。

## 3. 运动协议

| 模式 | 指令 | 用途 |
|---|---|---|
| MOVE P (0x00) | `EndPoseCtrl(X,Y,Z,RX,RY,RZ)` 单位 0.001mm / 0.001°，固件内部 IK | 末端位姿运动（抓取主用） |
| MOVE J (0x01) | `JointCtrl(j1..j6)` 单位 0.001°，无需 IK | 关节运动 / 限位恢复 / 大姿态调整 |

- **必须连续发送**：`MotionStream` 固定 100Hz 发目标帧；停止发帧后固件保持最后一个目标。
- 到位判定：位置误差 <2mm 且姿态 <1° 并保持 0.2s（可配）。
- 卡死检测：固件报「已到位」但 1.5s 内位姿不再变化且误差仍 >2×阈值 → 判异常回待机。
- 单次运动后**建议回起始位姿**（测试脚本已内置），不做连续高速运动。

### 3.1 平滑运动模式 `move_pose_smooth`（2026-11-27 新增）

**为什么**：分段模式（`move_pose`）每段 `start_stream → 发固定目标 → 等到位+settle
→ stop_stream`，段间必然停一次，肉眼可见"一顿一顿"。平滑模式整条轨迹只开一次
100Hz 指令流，用连续目标驱动固件，因此没有段间停顿。

**实现**（三个新文件，不改动既有接口语义）：

| 文件 | 内容 |
|---|---|
| `robot/profile.py` | 五次多项式速度曲线（端点速度/加速度为 0）、峰值速度系数、时长规划、直线路径采样、最短角插值 |
| `robot/stream.py::TrajectoryStream` | 连续轨迹流：每 10ms 回调计算当前目标并 `EndPoseCtrl`；`target_fn(t)->None` 表示结束 |
| `robot/smooth.py` | `move_pose_smooth()`：整路径预校验 → 速度规划 → 轨迹流执行 → 跟随偏差监控 → 终点收敛 |

**安全（比分段更细，不是更松）**：

1. **发送前整路径预校验**：把起点→终点直线按 `path_step_mm=10mm / path_step_deg=4°`
   采样，逐点校验 ①工作空间盒 ②数值 IK 收敛 ③关节软限位。
   起点若本来就略微越限（示教拖出/急停恢复停在非标称位姿），允许"保持现状"，
   但**不比当前更越界**。
2. **软跟随（自适应时间缩放）**：若实测落后当前指令超过 `lead_soft_mm`（15mm），
   轨迹推进自动减速（最低 15%），避免"指令跑在机械臂前面几十毫米"。
   这既保证跟随精度，也避免误触发中止。
3. **失控保护**：滞后超过 `deviation_abort_mm=45mm` 且持续 `0.5s` → 中止回待机。
4. 执行中每 10ms 检查 `arm_status` / 反馈新鲜度；结束时仍要求进入 3mm/1.5°
   并 settle 0.2s 才判完成。
5. 任何异常走原 `_abort()`：停流 → `MotionCtrl_2(0x00)` 回待机 → 锁定后续运动。

**调用方式**（脚本已默认使用，可用 `PIPER_SMOOTH=0` 退回分段）：

```python
arm.move_pose_smooth(x, y, z, rx, ry, rz, speed_percent=10)
# 返回：planned_duration_s / max_follow_dev_mm / final_error_mm / path_check.samples ...
```

已接入：`scripts/auto_grasp.py::move_to`、`scripts/grasp_demo.py::segment_move`、
`scripts/recover_block.py::move_to`、`benchmarks/piper_real` 的 `_move`
（`mode: "smooth"`，1 条指令）。

### 3.2 真机 A/B 量化对比（`scripts/motion_smooth_bench.py`）

50Hz 采样末端位姿，统计"运动中停顿采样数"（速度<3mm/s）、加速度峰值/RMS：

| 场景 | 指标 | 分段模式 | 平滑模式 |
|---|---|---|---|
| 100mm @10% | 运动中停顿采样 | **21** | **0** |
| | 最大加速度 mm/s² | 3858 | 2365 |
| | RMS 加速度 mm/s² | 806 | 651 |
| | 墙钟耗时 | 2.98s | 2.85s |
| 150mm @15% | 运动中停顿采样 | **29** | **3** |
| | 最大加速度 mm/s² | 4561 | 2705 |
| | RMS 加速度 mm/s² | 1136 | 799 |
| | 墙钟耗时 | 3.80s | 3.61s |

平滑模式另一项关键指标：**最大跟随偏差 11~20mm、终点误差 0.2~0.5mm/0.1°**。
报告原始数据：`debug/smooth_bench/report_*.json`。

> 结论：停顿基本消除（21→0、29→3），加速度峰值降 ~40%，总耗时反而略短；
> 代价是运动中途对跟随偏差做监控（软跟随会自动降速），不牺牲安全性。

### 3.3 平滑模式自检与回归

```bash
python3 scripts/smooth_selftest.py        # 曲线/路径校验/dry-run/越界拒绝（只读）
python3 scripts/motion_smooth_bench.py --distance-mm 100 --axis y --speed 10   # A/B
```

## 4. 安全限值（`configs/robot_control.yaml`）

| 项 | 默认值 | 硬约束 |
|---|---|---|
| 工作空间盒（base, mm） | x/y ∈ [-400, 400]，z ∈ [50, 500] | 目标必须盒内 |
| 单次位姿变化 | ≤30mm / ≤5° | 相对发送前实测位姿 |
| 单次关节变化 | ≤5°/关节 | 逐关节 |
| 平滑轨迹峰值速度 | 90 mm/s / 40 °/s | `motion.smooth.max_speed*` |
| 平滑整路径采样 | 10mm / 4° | 每点做 workspace+IK+关节校验 |
| 平滑软跟随 | 滞后>15mm 自动减速（最低15%） | `lead_soft_mm/lead_min_scale` |
| 平滑失控保护 | 滞后>45mm/12° 持续 0.5s 中止 | `deviation_abort_*` |
| 关节软限位（piper_x 名义） | j1 [-150,150]、j2 [0,180]、j3 [-170,0]、j4 [-89,89]、j5 [-89,89]、j6 [-180,180] | 真机实测与固件一致 |
| 关节限位容差 | 2° | 允许「原样保持」已在限位外的当前值（实测 j2 零点偏差），不新引入越界 |
| 速度 | 默认 5%，阶段3 10% | >30% 直接拒绝 |
| 超时 | 1~60s（默认 20s，夹爪 3s） | 越界拒绝 |
| 指令频率 | 目标流 100Hz（≤200Hz）；两次独立运动 API 间隔 ≥0.2s | — |
| 反馈掉线 | >0.5s 未更新判异常 | — |
| 位姿跳变护栏 | 保持/使能期间 Δ>3mm/2° 判异常 | — |

**关节限位的实测证据**：将臂置于 j2=+0.889°、j3=-0.833° 的边界姿态时，下发 `x-5mm`
（IK 需 j2=-2.12°）或 `z-5mm`（IK 需 j3=+0.23°）会被固件以 `TARGET_POS_EXCEEDS_LIMIT(0x04)`
拒绝；抬高 j2 至 +10.9° 后全部 ±5mm/±2° 目标均可执行。→ 固件真实限位与配置的
j2[0,180]、j3[-170,0] 一致，不是 PiPER H 的参数。

## 5. 异常处理与恢复（重要）

### 5.1 安全层行为
任何异常（`arm_status≠NORMAL`、反馈掉线、位姿跳变、等待超时、指令流线程异常、实际位移超护栏）
→ 立即停流 → `MotionCtrl_2(ctrl_mode=0x00,...)` 回待机 → 抛异常 → 锁定后续运动。

### 5.2 `arm_status=0x04`（目标角超限）——示教拖出限位的典型故障
- 现象：示教模式人手可把关节拖到名义限位外（实测 j2=-0.9°、j3=+1.4°）；此后切 CAN 模式
  下发任何末端目标，固件 IK 解出的关节仍超限 → 拒绝并锁存 `0x04`（示教/待机模式下会残留）。
- 恢复：`recover_joint_limits(arm, speed=5)` —— MOVE J，目标=当前关节，仅把越界关节夹回
  「限位内 1°」，100Hz 连发 `JointCtrl`，**实测 0.05~0.2s、≤1.6° 即清回 NORMAL**（有效关节
  指令即可解除锁存，无需复位/断电）。失败则停流回待机并抛异常。
- **重要**：臂长期停在 j2≈0 / j3≈0 的边界姿态时无法做 x 负向/下探运动；抓取前应先用
  `move_joints` 将 j2 抬到 ≥10°、j3 压到 ≤-5°（每步 ≤5°）。

### 5.3 回待机
```bash
# 程序内
arm.standby()          # 或退出 with 块自动执行
# 人工兜底（命令行，远程）
ssh robot "cd /home/mio/handeye_calibration && python3 - <<'EOF'
from piper_sdk import C_PiperInterface_V2
p=C_PiperInterface_V2('can0'); p.ConnectPort(piper_init=False)
for _ in range(3): p.MotionCtrl_2(0x00,0x00,0,0x00)
p.DisconnectPort()
EOF"
```

## 6. 真机实测数据（2026-11-26）

### 6.1 阶段1 零运动检查（`scripts/robot_check.py`）
- `ctrl_mode=TEACHING(0x02)`、`arm_status=NORMAL`、电机 6/6 使能；固件 `S-V1.9-1`。
- piper_x 正解 vs 位姿反馈：**Δpos=0.256mm / Δrot=0.001°**；数值 IK 解与当前关节差 0.093°。
- 1.2s 采样峰峰值全 0（无人手扶/无漂移）；**脚本运行前后 can0 TX 增量 = 0（零 TX）**。

### 6.2 阶段2 使能 + 零位移保持
`EnablePiper()` 0.03s；零位移保持 1.5s：**Δpos=0.000mm，Δrot=0.000°**，`arm_status=0x00`，无跳变。

### 6.3 阶段3 微小步进（速度 10%，每步回原位）
| 测试 | 到位误差 | 回位误差 | 耗时 |
|---|---|---|---|
| 平移 x +5mm | 0.318mm / 0.04° | 0.014mm / 0.00° | 0.37s |
| 平移 x -5mm | 0.131mm / 0.02° | 0.068mm / 0.00° | 0.37s |
| 绕 X +2° | 0.102mm / 0.05° | 0.141mm / 0.11° | 0.33s |
| 绕 X -2° | 0.178mm / 0.05° | 0.172mm / 0.08° | 0.33s |
| 俯视候选 绕 X +2° | 0.103mm / 0.04° | 0.105mm / 0.04° | 0.35s |
| 俯视候选 绕 Y +2° | 0.263mm / 0.06° | 0.249mm / 0.12° | 0.33s |
| 俯视候选 绕 Z +2° | 0.157mm / 0.11° | 0.093mm / 0.03° | 0.37s |
| 俯视候选 Z +20mm | 0.148mm / 0.03° | 0.294mm / 0.04° | 0.47s |
| 关节 j4 +2°（MOVE J） | 0.060° | 0.060° | 0.35s |

**结论：最大跟踪误差 0.318mm / 0.11°，最大回位误差 0.294mm / 0.12°；相机当前朝下的俯视姿态
±2° 微调全部稳定跟踪（EndPoseCtrl 可直接用于抓取）。**

整合复跑（`--stage all`，同一姿态、重复验证）数据略高但同量级：最大跟踪 **0.472mm / 0.16°**、
最大回位 **0.302mm / 0.12°**，仍远优于 2mm / 1° 阈值，说明小步进跟踪稳定可重复。

### 6.4 阶段4 夹爪空载开合（effort=500，即 0.5N·m）
| 命令 | 反馈 | 误差 | effort 原始值 |
|---|---|---|---|
| 全开 70mm | 69.30mm | 0.70mm | 205 |
| 全闭 0mm | 0.10mm | 0.10mm | -54 |
| 半开 35mm | 34.10mm | 0.90mm | 230 |

**实测有效行程 69.2mm（0.10 → 69.30mm）**，单次 0.84~0.92s，无卡死（两次运行一致）。
**夹住判定建议**：`gripper_close()` 后 `反馈开口 > 3mm`（未到位）或 `|effort|` 明显高于空载基线
（>~500 raw ≈0.5N·m）→ 判夹住；优先「反馈开口」，effort 辅助。抓取 effort 建议 500~1000。

### 6.5 记录文件
远程 `debug/robot_motion/move_test_<时间戳>.json`，含每步目标、到位位姿、误差、耗时、
arm_status/ctrl_mode 与夹爪 effort。本地同步目录 `debug/robot_motion/`。

## 7. 抓取建议参数

- **启动姿态**：先把臂移到离限位边界有裕量的姿态，例如
  `joints ≈ [-1.2, 11, -6, 28.4, -2.2, 6.0]°`（`pose ≈ (99.4, -0.7, 183.8 | -118.6, 6.4, -92.2)`），
  避免 j2≈0 边界导致下探被 0x04 拒绝。
- **速度**：接近/下探 5%，平移 10%，禁止连续高速；每次动作后可回安全起点。
- **步长**：单次 ≤30mm / ≤5°（本层强制），大范围移动请分步。
- **夹爪**：抓取前全开 70mm；闭合 effort 500~1000；用反馈开口 + effort 判定夹住。
- **相机**：当前腕部相机已朝下（俯视），±2° 姿态微调不影响跟踪。

## 8. 复现命令

```bash
# 同步到远程（本地为源码真源）
cd /home/shuo/zs_ws/handeye_calibration && ./scripts/sync.sh push robot scripts configs

# 阶段1 零运动检查（零 TX）
ssh robot 'cd /home/mio/handeye_calibration && python3 scripts/robot_check.py'

# 阶段2/3/4 分步测试：默认 dry-run（只打印 + 安全校验，不发送）
ssh robot 'cd /home/mio/handeye_calibration && python3 scripts/robot_move_test.py'
# 真机执行（必须现场有人、空间无障碍）
ssh robot 'cd /home/mio/handeye_calibration && python3 scripts/robot_move_test.py --execute --i-understand --stage all'
```

## 9. 未验证风险 / 注意事项

1. **碰撞防护等级 = 0（固件未启用）**：本层不做碰撞检测，动作必须人工盯着；按要求未改固件参数。
2. 夹爪抓取对象时的力/形变未测（只做空载开合）；抓取判定阈值需按实际物体微调。
3. 只验证了本姿态附近 ±5mm/±2° 与 Z+20mm 的跟踪；更大范围/更高速度（>10%）未验证。
4. 长时连续运动、CAN 高负载下的稳定性未做压力测试（指令流 100Hz 实测正常）。
5. 示教模式仍可拖出限位 → 每次启动建议先 `recover_joint_limits()`。
6. `move_joints` 已真机验证（±2°、限位恢复），但抓取编排应以 `move_pose` 为主、`move_joints` 仅用于起位姿调整。
