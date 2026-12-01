# 机器人主机全景图与使用规范

> 目的：一台电脑上装了好几套东西（我们的工程、同事的控制台、框架服务等），
> 本文说清楚**每套是什么、占什么资源、谁和谁会打架、什么时候用哪个**。
> 看完这一页就不会乱。

---

## 1. 硬件与接口

```
                     ┌─────────────────────────────┐
                     │      机器人主机 (ssh robot)   │
                     └──────────┬──────────────────┘
              USB-CAN 适配器 ×2 │
        ┌───────────────────────┴────────────────────────┐
        │ can0 (1Mbps)                     can1 (1Mbps)  │
        ▼                                                 ▼
  ┌───────────────┐                                ┌───────────────┐
  │ 左臂 PiPER X   │                                │ 右臂 PiPER X   │
  │ + 夹爪(102mm)  │                                │ + 示教手柄     │
  │ + 腕部相机     │                                │ (无夹爪)       │
  │ DaBai DC1     │                                │               │
  └───────────────┘                                └───────────────┘
```

| 资源 | 谁在用 | 规则 |
|---|---|---|
| `can0`（左臂） | 我们的工程 / 同事控制台 | **同一时刻只能有一个控制者** |
| `can1`（右臂） | 我们的工程（只读示教）/ 同事控制台 | 同上；右臂只做示教 |
| 腕部相机 | 只有我们的工程用 | **独占**（同一时刻一个进程） |
| GPU（12GB） | 我们的 RynnBrain / openpi | 二者不能同时跑（各约 8GB） |

---

## 2. 这台电脑上有哪几套软件

| # | 目录 | 谁维护 | 是什么 | 占资源 | 端口 |
|---|---|---|---|---|---|
| ① | `/home/mio/handeye_calibration` | **我们** | 手眼标定 + 安全运动层 + 两点抓放 + 双臂示教采集 | can0/can1 + 相机（用时） | — |
| ② | `/home/mio/ychen23/PIPER` | **同事 ychen23** | 3D 实时控制台：URDF 可视化 + MIT 力控 + 重力补偿 + 主从遥操作 | can0/can1（常驻读取） | **8765** |
| ③ | `/home/mio/ychen23/PIPER/gravity` | 同事 | 重力补偿模型（被 ② 调用） | — | — |
| ④ | `/home/mio/ngtn` | 同事/其他人（今天仍在更新） | VR tracker（Quest/VIVE）遥操作平台，模块化（tracker/body/ee/ik） | 未运行 | — |
| ⑤ | `/home/mio/SenseNova-RoboRSI` | **我们** | 大模型框架 + 真机 benchmark 服务（look/pick/place） | can0 + 相机 | 18710 |
| ⑥ | `/home/mio/SenseNova-RoboRSI` 内 RynnBrain | **我们** | 视觉大模型 grounding 服务 | GPU 8.3GB | 18902 |
| ⑦ | `/home/mio/openpi` | **我们** | π0.5 策略服务（VLA 推理） | GPU 7.9GB | 8000 |
| ⑧ | `/home/mio/piper_app` | 早期 | 单臂 demo（`run_left_demo.py`），已过时 | — | — |
| — | clash / ToDesk / docker registry | 系统 | 代理 / 远程桌面 / 镜像仓库 | — | 9090 / 37600 / 5000 |

**当前实际在跑的**（2026-12-01 16:10 检查）：只有 **② 同事的控制台**（pid 3217092，已连跑 4 天），
GPU 空闲、相机空闲、我们的服务都没起。

---

## 3. 冲突矩阵（重要）

| 想同时跑 | 能吗 | 原因 |
|---|---|---|
| 我们的抓放/采集 + 同事控制台 | ❌ | 同一条 CAN 两个控制者，会互相打架 |
| 我们的抓放 + 我们的采集 | ❌ | 都要控制 can0 / 都要用相机 |
| 我们的采集 + 相机 | ✅ （同一进程内） | 采集脚本自己管相机 |
| 同事控制台 + 相机 | ✅ | 它不用相机 |
| RynnBrain(18902) + openpi(8000) | ❌ | 12GB 显存放不下（各 ~8GB） |
| 我们的服务 + 同事控制台 | ⚠️ | 都是只读时没事；一旦有控制帧就冲突 |
| 端口 8765 / 18710 / 18902 / 8000 | ✅ | 互不重叠 |

**一句话：同一时刻，一条 CAN 只允许一个"控制者"；相机和 GPU 也是独占。**

---

## 4. 我该用哪个？（按目的选）

| 你想做的事 | 用哪套 | 命令 |
|---|---|---|
| 机械臂两点抓放（演示/验证） | ① 我们的 | `python3 scripts/servo_two_point.py --execute --i-understand --record` |
| 拖动右臂、左臂跟随、**采数据**（做模仿学习/VLA） | ① 我们的 | `bash scripts/teleop_collect.sh` |
| 看 3D 实时构型、做**力控/重力补偿/主从遥操作** | ② 同事的控制台 | `cd /home/mio/ychen23/PIPER && bash ui/run.sh` |
| 让大模型框架驱动真机（look/pick/place） | ⑤ 框架 | `bash work/zs_stack/start_piper_bench.sh start` |
| 视觉定位（RynnBrain 9B） | ⑥ | `bash work/zs_stack/start_rynn.sh start` |
| π0.5 策略推理 | ⑦ | `cd /home/mio/openpi && bash serve.sh` |
| 先不动任何东西，只看看状态 | 只读 | `python3 scripts/robot_check.py` |

---

## 5. 开工前检查清单（30 秒）

```bash
ssh robot
cd /home/mio/handeye_calibration

# 1) 有没有别人在跑机器人相关程序
pgrep -af "server.py|teleop_mirror|servo_two_point|piper_real|serve_policy|rynn"

# 2) 端口占用
ss -tlnp 2>/dev/null | grep -E ":8765|:18710|:18902|:8000"

# 3) 两臂状态（是否有人正在控制）
python3 scripts/robot_check.py        # 只读，零 TX
```

- 如果发现 **2）中有 8765（同事控制台）**，而你要跑我们的脚本：
  先和同事确认，然后停掉它：`kill -INT <pid>`（它会先请求急停再退出）
- 如果发现我们的服务在跑，先 `stop`（见第 7 节）

---

## 6. 收工清理（很重要）

| 你跑过 | 收尾命令 |
|---|---|
| 我们的抓放/采集 | 脚本结束会自动 standby；再 `pgrep` 确认无残留 |
| 框架 benchmark 服务 | `bash work/zs_stack/start_piper_bench.sh stop` |
| RynnBrain | `bash work/zs_stack/start_rynn.sh stop` |
| openpi | `kill -INT $(ss -tlnp | grep :8000 | grep -o 'pid=[0-9]*' | cut -d= -f2)` |
| 同事控制台 | 由同事在他终端 Ctrl+C（或 `kill -INT 3217092`，会先急停） |
| 相机被占 | `pkill -f orbbec_`（等 1~2 秒） |

---

## 7. 各套的启动/停止速查

```bash
# ① 我们的工程
cd /home/mio/handeye_calibration
python3 scripts/robot_check.py                       # 只读自检
python3 scripts/servo_two_point.py --dry-run          # 抓放规划
python3 scripts/servo_two_point.py --execute --i-understand --record
bash scripts/teleop_collect.sh                        # 双臂示教采集

# ② 同事的控制台（3D + 力控 + 遥操作）
cd /home/mio/ychen23/PIPER
bash ui/run.sh --can can0 --master-can can1           # http://127.0.0.1:8765
bash ui/run.sh --demo --port 8766                     # 无硬件演示
# 访问：ssh -L 8765:127.0.0.1:8765 robot 然后浏览器开 http://127.0.0.1:8765

# ⑤⑥ 框架 + RynnBrain
cd /home/mio/SenseNova-RoboRSI
bash work/zs_stack/start_piper_bench.sh start|stop
bash work/zs_stack/start_rynn.sh start|stop|status

# ⑦ π0.5
cd /home/mio/openpi && bash serve.sh                  # ws://127.0.0.1:8000
```

---

## 8. 我们的工程和同事那套的关系

| 维度 | ① 我们的（handeye_calibration） | ② 同事的（ychen23/PIPER ui） |
|---|---|---|
| 控制方式 | 位置伺服 / 关节伺服 + 安全层 | MIT 力矩（Kp/Kd/t_ref）+ 重力补偿 |
| 强项 | 手眼标定、视觉抓取、连续轨迹、示教采集 | 3D 实时可视化、力控、重力补偿、主从遥操作 |
| 夹爪 | 控制（0~100mm） | **不控制** |
| 相机 | 用（腕部 RGB-D） | 不用 |
| 典型用途 | 自动化抓放、数据采集 | 人工拖拽示教、柔顺实验 |

**互补关系**：同事那套适合"人拖着动"和"力控实验"，我们这套适合"自动化任务 + 采数据"。
两套**不要同时控制机器臂**，切换前先停掉一套。

---

## 9. 需要记住的三条

1. **一条 CAN 一个控制者** —— 切换系统前先停上一套。
2. **相机是独占的** —— 打不开就先 `pkill -f orbbec_`。
3. **GPU 只有 12GB** —— RynnBrain 和 π0.5 二选一。
