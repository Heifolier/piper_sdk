# 换一台相同机械臂（含右臂 can1）——完整移植步骤

> 适用：另一台**完全一样**的 PiPER X（例如右臂），或同一台臂换电脑。
> 核心原则：**一台臂一套标定**。相机在夹爪上 → 手眼外参、工具偏移、两个示教点
> 都跟"这台臂+这个相机"绑定，换臂必须重标定，不能拷结果直接用。

---

## 0. 准备清单

| 项 | 要求 |
|---|---|
| 机械臂 | PiPER X 6 自由度，固件与现役一致（S-V1.9-1 实测） |
| CAN | 右臂对应接口（通常 can1），1 Mbps |
| 相机 | 同款 Orbbec DaBai DC1（或重新标定内参） |
| 电脑 | 能装 Python 3.8~3.11 + OrbbecSDK v1.10.37 |
| 标定板 | 与现用一致的棋盘格（`configs/calibration.yaml` 里定义） |

---

## 1. 复制工程

```bash
# 方式 A：从现役机器整目录拷贝（不含 data/、debug/ 等运行时产物，仓库已清理）
rsync -av robot:/home/mio/handeye_calibration ~/handeye_calibration_right
cd ~/handeye_calibration_right

# 方式 B：git clone（若已入库）
git clone <repo> handeye_calibration_right
```

> 仓库里**不含**采集数据、调试视频、日志（都已清理/归档），只有代码+配置+标定结果。

---

## 2. 环境

```bash
sudo apt install -y python3 python3-opencv python3-numpy python3-scipy python3-yaml can-utils
pip3 install piper-sdk
# OrbbecSDK v1.10.37 放到 /home/<user>/orbbec_v1/sdk/OrbbecSDK_v1.10.37
cd native && bash build.sh && bash build_depth.sh
```

改 `drivers/` 里 SDK 路径（如有不同）：
`configs/camera.yaml` 的 `sdk.root` 或驱动里的 `SDK_ROOT` 环境变量。

---

## 3. CAN：切到右臂（can1）

```bash
# 1) 起 can1（1Mbps）
sudo ip link set can1 up type can bitrate 1000000
ip -details link show can1 | head -3        # 期望 ERROR-ACTIVE

# 2) 改白名单（二选一）
#    A. 配置文件：configs/robot_control.yaml
#         arm:
#           can: can1
#           allowed_can: [can1]
#    B. 临时环境变量
export PIPER_CAN=can1
```

`configs/arm.yaml` 里把台账改成 `name: right`、`can: can1`，避免以后混淆。

> 注意：**左右臂不能同时上电运动**。移植时先断开/停用左臂，或在另一台电脑上做。

---

## 4. 相机

```bash
# 检查内参读取（会打印 fx/fy/cx/cy 与支持的分辨率）
python3 -m drivers.orbbec_camera --check

# 深度对齐自检（可选，验证 RGB-D 对齐）
python3 tools/rgbd_check.py
```

若换的不是同款相机：更新 `configs/camera.yaml`（内参由设备自动读取，这里只是留档）。

---

## 5. 重新标定（三步，必须做）

### 5.1 手眼标定（相机→法兰）

```bash
# 采集 30~40 组：棋盘放桌面，机械臂多姿态（含平移+旋转），每组按提示采集
python3 scripts/collect.py --session data/sessions/session_$(date +%Y%m%d_%H%M)

# 求解 + 留出验证
python3 scripts/calibrate.py --session <上面的 session 目录> --validate
python3 scripts/validate.py --session <session 目录>
```

**判据**：`results/validation.json` 中 `holdout.trans_err_mm < 5`、`rot_err_deg < 1`。
参考值（左臂）：3.4 mm / 0.28°。

### 5.2 工具偏移（法兰→夹爪中心）

```bash
python3 scripts/calibrate_tool.py            # 按提示用方块夹取标定
# 结果写入 configs/tool_offset.yaml
```

参考值（左臂）：`[-22.3, 33.2, 109.2] mm`，|t|≈116 mm，需与实测夹爪长度一致。

### 5.3 两点示教（抓取位 / 放置位）

```bash
# 进入拖动示教模式，把臂摆到"夹住物体"的位姿，读当前位姿
python3 scripts/servo_two_point.py --capture
# 同样方法取"放开物体"的位姿

# 写入 configs/servo_points.yaml
#   grasp: [x, y, z, rx, ry, rz]
#   drop:  [x, y, z, rx, ry, rz]
```

> 取点要点：抓取位取"夹爪中心正好夹住物体"的位姿；放置位取"放开时末端位置"，
> 一般比箱口高 0~20 mm（太高会摔、太低会撞箱沿）。

---

## 6. 验证（阶梯）

```bash
python3 scripts/robot_check.py                                  # 只读
python3 scripts/robot_move_test.py --stage 3 --execute --i-understand
python3 scripts/servo_two_point.py --dry-run                    # 路径校验
python3 scripts/servo_two_point.py --execute --i-understand --record   # 真机
```

判据：`grasped=True`、终点误差 <1 mm、视觉确认入箱、录像可回放。

---

## 7. 与原臂的差异清单（逐项确认）

| 项 | 左臂现状 | 新臂要改 |
|---|---|---|
| CAN | can0 | can1 + `allowed_can` |
| 台账 | `configs/arm.yaml: name: left` | `name: right` |
| 手眼 | `results/handeye.yaml` | **重标定覆盖** |
| 工具偏移 | `configs/tool_offset.yaml` | **重标定覆盖** |
| 两个示教点 | `configs/servo_points.yaml` | **重新取点** |
| 工作空间盒 | `robot_control.yaml: limits.workspace_mm` | 若安装位置不同需调 |
| 关节软限位 | `limits.joint_limits_deg` | 一般相同；有差异按实测调 |
| 相机 | 同一台可共用 | 换相机则内参自动读、手眼重标 |

---

## 8. 常见问题

- **`CAN 接口 'can1' 不在白名单`**：没改 `allowed_can`，见第 3 步。
- **抓取总是差 1~2 cm**：多半是没重标定就用了旧结果，或取点姿态与运行时姿态差异大。
- **`0x04` 频繁**：新臂的安装姿态不同，工作空间/关节限位需按现场调整。
- **相机打不开**：先 `pkill -f orbbec_`，确认没有别的进程占用。
- **左右臂搞混**：`configs/arm.yaml` 是台账，接错 CAN 会立即被白名单拒绝——这也是保护。

---

## 9. 完成后

1. 把新臂的 `results/`、`configs/tool_offset.yaml`、`configs/servo_points.yaml` 一起提交/备份；
2. 在 `configs/arm.yaml` 里记录日期与标定人；
3. 若要接入上层框架（SenseNova-RoboRSI 等），见框架侧 `benchmarks/piper_real/` 的接入说明，
   只需把 `can` 与标定文件路径指向新臂即可。
---

## 10. 一台示教、另一台执行（同构型双臂，已有两只臂时）

两臂同构、**并排且同向**时，关节角语义一致 → 可以"右臂拖动示教、左臂执行"。
现役配置：右臂法兰装**示教手柄**（无夹爪）、左臂装夹爪。

### 10.1 前置

- 两臂各自接独立 CAN（左 can0 / 右 can1），同一台电脑；
- 示教臂切到**拖动示教模式**（`ctrl_mode=0x02`）；
- 两臂**不要同时运动**（一次只动一条臂）。

### 10.2 录制（只读，不发任何帧）

```bash
# 右臂(can1)在示教模式下人工拖动；动起来后的数据才记录，静止 4 秒自动结束
python3 tools/teach_replay.py record --can can1 --out teach/task1.json --duration 600 --idle-stop 4
```

- 采样 100Hz，记录 6 关节角 + 手柄握合量（手柄映射到夹爪通道）；
- **捏合/松开手柄**可以教夹爪开合的时机（阈值 `configs/robot_control.yaml: teach_replay.grip_close_mm`）。

### 10.3 预演（不动机器人）

```bash
python3 tools/teach_replay.py replay --in teach/task1.json --can can0 --speed 0.3 --dry-run
```

- 会做关节软限位校验；两臂零位微小差异导致的轻微越限会被**自动夹紧到限位内**（正常现象）；
- 看 `play_duration_s` 与倍速是否合适。

### 10.4 回放

```bash
python3 tools/teach_replay.py replay --in teach/task1.json --can can0 \
  --speed 0.3 --execute --i-understand
```

流程图：`使能 → 平滑对齐到示教起点 → 100Hz 连续关节轨迹回放 → 回待机`。

### 10.5 注意

| 项 | 说明 |
|---|---|
| 速度 | 人工拖动峰值可达 130°/s，回放建议 `--speed 0.25~0.4` |
| 零位差异 | 两臂同一姿态的关节角可能差 1~3°，回放会自动夹紧到限位；需更精确时用各自标定 |
| 工具差异 | 示教臂无夹爪/工具不同 → 只能迁移**手臂轨迹**；抓取点要在执行臂上用其自身工具偏移换算 |
| 夹爪 | 手柄握合量映射到夹爪开/合阈值（非连续跟随），足够教"何时夹/何时放" |
| 安全 | 回放期间清空执行臂周围；不要同时操作两臂 |
