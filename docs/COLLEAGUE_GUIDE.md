# 同事上机使用指南（直接 SSH 到机器人主机）

> 适用场景：你已经拿到机器人主机的 SSH 账号，**不需要在自己电脑装任何环境**，
> 登录后用现成的代码/标定/数据链路即可。
> 本文所有命令都在**机器人主机**上执行。

---

## 1. 连上机器人主机

向管理员要：主机 IP、SSH 用户名、密码（或密钥）。

```bash
ssh <用户名>@<机器人主机IP>
# 如果是非 22 端口：ssh -p <端口> <用户名>@<IP>
```

首次连接输入 `yes` 接受指纹，然后输密码。

登录后先确认环境（**都应该已装好，不需要 pip install**）：

```bash
python3 -V                    # 期望 3.10.x
python3 -c "import numpy, cv2, yaml, scipy, piper_sdk; print('deps ok')"
ip -brief link show can0 can1 # 期望两条 CAN 都是 UP
```

---

## 2. 代码与数据在哪

```bash
cd /home/mio/handeye_calibration     # 工程目录（共享账号直接可用）
ls                                   # 应看到 README.md docs scripts tools robot ...
```

| 位置 | 内容 |
|---|---|
| `scripts/` | 核心脚本（抓放、检查、标定） |
| `tools/` | 诊断/示教采集工具 |
| `docs/` | 全部文档（**先看 `docs/AI_ONBOARDING.md`**） |
| `configs/` `results/` | 配置与标定结果 |
| `data/teleop/` | 示教采集数据（每次一个会话目录） |
| `debug/` | 运行时的录像/日志（自动生成） |

> 如果你用的是**独立账号**（不是共享的 `mio`），可能没有该目录权限。两个办法：
> ① 请管理员把你加入可访问组；② 复制到自己 home 用：
> ```bash
> cp -r /home/mio/handeye_calibration ~/    # 约 3MB，含代码与标定
> cd ~/handeye_calibration
> ```

---

## 3. 先做只读自检（不动机械臂）

```bash
cd /home/mio/handeye_calibration
python3 scripts/robot_check.py
```

期望最后一行：`结果：PASS —— 状态正常…`。
这一步**不发送任何运动指令**（零 TX），随便跑。

---

## 4. 常用操作（按用途）

### 4.1 左臂两点抓放（演示/验证）

```bash
# 只规划、不运动（安全）
python3 scripts/servo_two_point.py --dry-run

# 真机执行（周围清空后再跑；会录像）
python3 scripts/servo_two_point.py --execute --i-understand --record
```

### 4.2 双臂实时示教采集（拖动右臂，左臂跟随并录数据）

```bash
bash scripts/teleop_collect.sh
```

- 自动：左臂回零 → 对齐右臂 → 开始跟随 + 录数据
- 按 **回车**：结束当前集、开始下一集；输入 **q 回车**：结束采集
- 数据在 `data/teleop/teleop_<时间>/episode_0001.jsonl` …
- 详见 `docs/TELEOP_COLLECT.md`

### 4.3 只读看两臂状态

```bash
python3 tools/teleop_mirror.py --dry-run --duration 3 --no-record
# 或逐个看：
python3 - <<'PY'
import time
from piper_sdk import C_PiperInterface_V2
for can in ("can0", "can1"):
    p = C_PiperInterface_V2(can_name=can); p.ConnectPort(piper_init=False); time.sleep(0.6)
    s = p.GetArmStatus().arm_status
    j = p.GetArmJointMsgs().joint_state
    print(can, "ctrl=%d status=%d" % (s.ctrl_mode, s.arm_status),
          [round(v/1000, 1) for v in (j.joint_1, j.joint_2, j.joint_3,
                                      j.joint_4, j.joint_5, j.joint_6)])
PY
```

### 4.4 把数据拷回自己电脑

在你**本地**电脑执行（不是机器人主机上）：

```bash
# 拷某个会话目录
rsync -av <用户名>@<机器人主机IP>:/home/mio/handeye_calibration/data/teleop/teleop_20261201_120020/ ~/Downloads/

# 或直接 scp
scp -r <用户名>@<IP>:/home/mio/handeye_calibration/data/teleop/<会话>/ ~/Downloads/
```

---

## 5. 安全红线（务必遵守）

1. **两臂不要同时运动**：左臂（can0）由程序控制；右臂（can1）只做手动示教。
2. **右臂示教开关保持打开**（它是 leader）；**左臂示教开关必须关闭**（否则程序控制不了它）。
3. **真机运动前先 `--dry-run`**，并确认机械臂周围（含纸箱、线缆、人）都已清空。
4. **速度上限 30%**（配置里有硬限制，不要试图绕过）。
5. **跑完把服务/进程停掉**：Ctrl-C 或 `q` 结束；确认没有残留：
   ```bash
   pgrep -af "teleop_mirror|servo_two_point|piper_real|serve_policy"
   ```
6. **相机是独占的**：同一时刻只能一个进程用；若打不开，先 `pkill -f orbbec_`，等 1~2 秒。
7. **不要动别人的进程**；用之前先看有没有人在跑（见上一条命令）。
8. 遇到 `arm_status=0x04`（超限）：程序会提示；确认目标/姿态合理后再试，不要反复硬试。

---

## 6. 排障速查

| 现象 | 原因/处理 |
|---|---|
| `CAN 接口不在白名单` | 我们的代码默认只允许 can0；换臂需改 `configs/robot_control.yaml: arm.allowed_can` |
| `arm_status=0x04` | 目标超关节限位；程序 `enable()` 会自动清，仍反复出现说明姿态/路径不合理 |
| 左臂不动 / 提示示教模式 | 把左臂控制盒的**示教开关关掉** |
| 相机打不开 | 别的进程占用：`pkill -f orbbec_`，等 2 秒 |
| 跟随很慢/误差大 | 拖慢一点，或启动时 `--speed 30`；误差持续 >10° 说明超出左臂行程 |
| 夹爪没全开 | 已修正为 100mm 映射；确认 `motion.teleop.gripper_max_mm: 100` |
| `git clone` 要到代码副本 | 公有仓库：`git clone https://github.com/Heifolier/piper_sdk.git`（或直接在本机目录用） |

更完整的排障见 `docs/TROUBLESHOOTING.md`。

---

## 7. 和你自己电脑上的工作怎么配合

- **只想用机器人**：直接 ssh 上来跑命令即可，代码/标定/环境都是现成的（推荐）。
- **想在自己电脑上改代码**：仓库是**私有**的，需要先被邀请：
  1. 管理员在 GitHub 仓库 `Settings → Collaborators → Add people` 里加你的账号（Write 权限可推送）；
  2. 你接受邮件/通知里的邀请；
  3. 然后：
     ```bash
     git clone git@github.com:<管理员>/<仓库名>.git
     # 或 HTTPS（用你自己的 GitHub token 当密码）
     git clone https://github.com/<管理员>/<仓库名>.git
     ```
  4. 改完 `git push`；在机器人主机上 `git pull`。
- **注意**：`data/teleop/` 与 `debug/` 是运行时数据，不在 git 里，需要自己用 `rsync` 拷走。

---

## 8. 需要求助时，请提供

1. 你执行的完整命令；
2. 终端输出（尤其报错最后 20 行）；
3. 时间点（方便查日志）；
4. 两臂状态：`python3 scripts/robot_check.py` 的输出。
