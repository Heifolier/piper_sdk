# 第二台主机（piper / wjh@192.168.20.149）配置记录

> 这台主机接两只 PiPER X（左臂带夹爪 can1、右臂带示教手柄 can0），
> 用途：独立的双臂示教采集 + 陈阳的 3D 控制台 + （后续）双相机视觉。

## 1. 基础环境

| 项 | 配置 |
|---|---|
| 系统 | Ubuntu 22.04.5，Python 3.10.12 |
| 代码仓库 | `~/handeye_calibration`（git clone 自 GitHub，可 `git pull` 更新） |
| Python 依赖 | numpy 1.26.4、scipy、pyyaml、**piper_sdk 0.7.0a1**、**pinocchio 4.1.0（pin）** |
| 网络 | WiFi `192.168.20.149`（公司网）；有线 `192.168.250.81`（设备网，暂未用） |

## 2. CAN 映射（**与 robot 主机相反！**）

| CAN | 角色 |
|---|---|
| **can0** | **右臂**（示教手柄，leader / master） |
| **can1** | **左臂**（夹爪，follower / slave） |

环境变量（已写入 `~/.bashrc` / `~/.profile`）：

```bash
export PIPER_ALLOWED_CAN=can0,can1
export PIPER_LEADER_CAN=can0
export PIPER_FOLLOWER_CAN=can1
```

## 3. CAN 自动拉起

- 开机：`piper-can.service`（enabled）
- 插拔 USB-CAN：`/etc/udev/rules.d/99-piper-can.rules` → 自动执行 `/usr/local/bin/piper-can-up.sh`
- 手动：`sudo /usr/local/bin/piper-can-up.sh`

## 4. 我们的工程（handeye_calibration）

```bash
cd ~/handeye_calibration
PIPER_ALLOWED_CAN=can0,can1 python3 scripts/robot_check.py --can can1   # 只读自检
PIPER_LEADER_CAN=can0 PIPER_FOLLOWER_CAN=can1 bash scripts/teleop_collect.sh   # 示教采集
```

> 相机未装时采集脚本自动不录像。

## 5. 陈阳的 3D 控制台（ychen23/PIPER）

已从 robot 主机拷贝代码到 `~/PIPER`（已排除日志/备份），并安装 pinocchio。

```bash
cd ~/PIPER
./run_local.sh          # 默认 slave=can1(左臂)、master=can0(右臂)，端口 8765
```

- 浏览器访问（从本机端口转发）：
  ```bash
  ssh -N -L 8765:127.0.0.1:8765 piper
  # 打开 http://127.0.0.1:8765
  ```
- 只读启动；点【使能/开始】才会控制 can1（左臂）——**与我们的采集脚本互斥**
- 界面只认 `127.0.0.1:8765`（端口必须一致）

## 5.5 相机（两台 DaBai DC1）

| 位置 | 序列号 | 用途 |
|---|---|---|
| 腕部（左臂，随动） | `CC1Z862006E` | 手眼标定 / 抓取 |
| 第三视角（固定支架） | `CC1V862001H` | 全局观察 / 数据采集 |

- 桥接支持 `--list` 列出设备、`--serial <SN>` 指定设备（多相机必需）
- 两路可同时打开（已验证）
- 采集配置：`configs/collect_piper.yaml` 里 `camera.serial` 指定用哪台

## 5.6 标定状态（2026-12-03）

| 项 | 状态 | 数值 |
|---|---|---|
| 手眼标定（相机→法兰） | ✅ 完成 | 留出误差 **3.20 mm / 0.44°**（阈值 5mm/1°） |
| 采集数据 | 5613 帧 → 36 关键帧 | 位置范围 350mm、姿态 23.6° |
| 工具偏移（法兰→夹爪中心） | ✅ 已抓取验证 | t_E=[-22.3, 33.2, 109.2]mm（继承，抓取成功） |
| 第三视角外参 | ⏳ 待做 | — |

- 结果文件：`results/handeye.yaml`、`results/validation.json`
- 原始采集：`data/sessions/calib_piper_01/`（295MB）

## 5.7 已知问题：深度流无效（2026-12-03）

- 现象：`DepthCamera` 读到的深度 **0% 有效像素**（全 0）；`align=none` 读帧超时
- 彩色流正常（手眼标定用的是彩色，结论不受影响）
- 待查：深度 profile / 对齐 / 相机深度开流配置；对比机器人主机同一台 DC1 的 depth bridge 参数
- 影响：视觉抓取改用「桌面平面 z=0 + 相机位姿」反算（`tools/grasp_verify.py --plane-z-mm 0`）
- 2026-12-03 已用该方式成功夹起 999 感冒灵盒子，工具偏移验证通过

## 5.9 第三视角外参标定 ✅（2026-12-04 完成）

结果：`results/extrinsic_third.yaml`
| 项 | 值 |
|---|---|
| 第三相机位置（基座系） | (-59, -252, 477) mm |
| 外参验证 | 板角点重投影 0.07px，红片独立验证 2.4px |

方法（最终采用）：
1. 板上贴**红色泡沫片**作为非对称标记
2. 腕部相机（RGB-D + 手眼标定）给出 70 个板角点的基座坐标
3. 第三视角相机检测同样 70 个角点像素
4. `cv2.solvePnP(基座3D点, 第三视角像素)` → 第三相机位姿
5. 棋盘 180° 歧义用红片投影挑选（2.4px vs 342px）

工具：`tools/extrinsic_calib.py`（双相机同拍法）、`tools/extrinsic_from_session.py`（会话法）、
/tmp/ext_pnp.py（最终采用：基座角点 PnP + 红片消歧，待整理进仓库）

历史障碍（已解决/绕过）：
- `tools/extrinsic_calib.py`：两台相机同拍板（需腕部看全板）
- `tools/extrinsic_from_session.py`：用标定会话反算板位姿 + 第三视角检测

遇到的障碍：
1. 腕部相机看全板时**夹爪手指挡住板子下边**（少一行角点 → 检测失败）
2. 标定板（10×7 内角点）对 **180° 旋转对称**，PnP 有歧义 → 会话 36 帧归一后仍不收敛
3. 机械臂在高位/大角度姿态频繁 **0x04 限位 / IK 无解 / 超出工作空间盒**

下次建议方案（任选）：
- **A. 手持示教姿态**：打开示教开关，人手动把臂摆到"腕部看全板"的姿态（避开 IK/限位问题），再跑 `tools/extrinsic_calib.py`（无需 `--poses`）
- **B. 非对称标定板**：在板上贴一个不对称标记（如一个红色小方块），用标记方向消除 180° 歧义
- **C. 加宽工作空间盒 + 放宽 j2/j3 软限位**后重试自动摆位

## 6. 待办

- [ ] 第三视角相机安装后：从 robot 主机拷 OrbbecSDK、加双相机支持、双路录像
- [ ] 腕部相机手眼标定（棋盘格 10×7 / 30mm）
- [ ] 第三视角外参标定
- [ ] 正式采集数据集
