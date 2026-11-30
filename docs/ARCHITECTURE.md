# 架构说明：模块职责与数据流

> 目标：让接手的人（或 AI）在 10 分钟内知道"哪一层管什么、数据怎么流、改哪里"。

---

## 1. 分层

```
            ┌─────────────────────────── 上层应用 ───────────────────────────┐
            │ scripts/servo_two_point.py   两点抓放（主演示）                  │
            │ scripts/auto_grasp.py        视觉抓取（可选）                    │
            │ scripts/pi05_runner.py       π0.5/VLA 执行桥接（可选）           │
            └───────────────────────────────┬────────────────────────────────┘
                                            │ 只调用运动/视觉 API
            ┌───────────────────────────────▼────────────────────────────────┐
            │ 运动层 robot/                                                   │
            │  control.py    PiperCommander：唯一对外的运动入口               │
            │  safety.py     限值闸门（工作空间/限位/速度/超时/状态/频率）     │
            │  smooth.py     位置伺服 + 连续轨迹执行器（含自适应跟随）         │
            │  trajectory.py 路径圆角 + 前向/后向速度规划                     │
            │  stream.py     200Hz 采样线程 / 100Hz 指令流 / 轨迹流            │
            │  profile.py    速度曲线（五次多项式等）                          │
            │  ik.py         正解 + 数值 IK（仅用于校验，不参与实时控制）      │
            │  recover.py    超限恢复（把关节夹回限位内）                      │
            └───────────────────────────────┬────────────────────────────────┘
                                            │ CAN / USB
            ┌───────────────────────────────▼────────────────────────────────┐
            │ 设备层 drivers/ + native/                                       │
            │  piper_robot.py       只读状态采样（200Hz）                      │
            │  orbbec_camera.py     彩色相机（经 C++ 桥接）                    │
            │  depth_camera.py      彩色 + 对齐深度（640x480 / 640x400）       │
            │  native/*.cpp         OrbbecSDK v1 桥接（stdout 传 JPEG）        │
            └─────────────────────────────────────────────────────────────────┘

            ┌────────────────────────── 感知层 vision/ ──────────────────────┐
            │ geometry.py  反投影/坐标系变换/深度过滤                          │
            │ chessboard.py 棋盘角点与位姿                                    │
            │ objects.py / targets.py / pipeline.py  目标检测与定位           │
            │ overview: scripts/quick_locate.py 是"现场专用"的物理约束检测器  │
            └─────────────────────────────────────────────────────────────────┘
```

---

## 2. 一次运动的完整数据流

以"两点抓放"为例：

```
1) 读状态     Sampler(200Hz) ──► ArmState(x,y,z,rx,ry,rz, joints, gripper, status)
2) 规划       Waypoint 列表 ──► trajectory.plan_trajectory()
                 ├─ 路径：直线 + 圆角（贝塞尔）
                 └─ 速度：前向/后向扫描 + 曲率/角速度限速 → t(s) 时间轴
3) 校验       smooth.validate_path()  逐 10mm/4° 采样：
                 workspace 盒 + 数值 IK 收敛 + 关节软限位（多初值、链式种子）
4) 下发       TrajectoryStream(100Hz) → EndPoseCtrl(目标位姿)
                 时间轴推进速度随"实际落后指令"自适应（落后就放慢）
5) 监控       每 10ms：arm_status / 反馈新鲜度 / 跟随偏差（超限中止回待机）
6) 结束       终点到位判定（≤3mm/1.5° 且稳定 0.2s）→ 写 JSON/录像
```

单位约定（全工程统一，只在驱动最底层换算成 SDK 整数）：

| 量 | 单位 |
|---|---|
| 末端位置 | mm |
| 姿态 | deg，RPY = ZYX 内旋（`R = Rz·Ry·Rx`），与固件反馈一致 |
| 关节 | deg |
| 速度 | 百分比（1~30） |
| 夹爪 | mm 开口 |
| 时间 | s |

---

## 3. 各文件职责（速查）

| 文件 | 职责 | 不要在这里做什么 |
|---|---|---|
| `robot/control.py` | 连接/使能/模式切换/所有运动入口/异常回待机 | 不要绕过 safety 直接发帧 |
| `robot/safety.py` | 所有限值的唯一来源与校验 | 不要在这里做运动学 |
| `robot/smooth.py` | 位置伺服、连续轨迹执行、跟随监控 | 不要在这里做路径/速度规划（在 trajectory.py） |
| `robot/trajectory.py` | 纯数学：路径几何 + 速度规划 | 不碰硬件、不发指令 |
| `robot/stream.py` | 线程与指令流 | 不做业务逻辑 |
| `drivers/*` | 设备 IO | 不做安全判断 |
| `vision/*` | 视觉算法 | 不做运动 |
| `scripts/*` | 业务流程编排 | 不实现底层协议 |

---

## 4. 关键设计决定（为什么这样）

1. **运动层统一入口**：所有运动必须经过 `PiperCommander`，安全校验只做一处，
   换臂时不用改脚本。
2. **校验与执行分离**：数值 IK 只在"发送前校验"用；真实运动由固件内部 IK 完成，
   避免"模型误差导致机械臂不动"。
3. **位置伺服 + 连续轨迹两种模式**：
   - 位置伺服：单目标、精确停靠，适合交互点；
   - 连续轨迹：多途经点圆角过渡、只在停靠点停，适合搬运。
4. **自适应时间轴**：规划速度可能超过固件能力，执行时按实际跟随误差放慢时间推进，
   既不甩开机械臂也不会误触中止。
5. **停靠点由业务指定**：`Waypoint(stop=True)` 只有抓取/放置/结束三处，其余全部连续。

---

## 5. 配置与标定的关系

```
configs/arm.yaml            机械臂台账（名字/CAN）
configs/robot_control.yaml  安全限值 + 运动参数（与具体臂无关的通用参数）
configs/camera.yaml         相机内参留档（运行时由设备读取）
configs/calibration.yaml    棋盘/采集参数
results/handeye.yaml        相机→法兰（**跟臂+相机绑定**）
configs/tool_offset.yaml    法兰→夹爪中心（**跟夹爪绑定**）
configs/servo_points.yaml   抓取位/放置位（**跟工位绑定**）
configs/vision.yaml         视觉阈值
configs/pi05.yaml           π0.5 桥接
```

换臂/换相机/换工位时，只需要替换后三项标定文件；代码与通用参数不动。

---

## 6. 扩展点

| 想加 | 做法 |
|---|---|
| 新的运动原语 | 在 `robot/smooth.py` 加函数，`control.py` 加薄委托，脚本调用 |
| 新视觉目标 | 在 `scripts/quick_locate.py` 或 `vision/objects.py` 加检测器与物理约束 |
| 新上层策略 | 参考 `pi05/` 的 obs/action 适配，加一个 `*_runner.py` |
| 新夹爪/末端 | 更新 `configs/tool_offset.yaml` 与 `robot_control.yaml` 的 gripper 段 |
| 接机器人框架 | 把 `look/pick/place/home/verify` 映射到本工程的 `PiperCommander` 调用 |
