# 第二台主机（piper）手眼标定流程

> 主机：`wjh@192.168.20.149`；两臂 CAN：**can0=右臂（手柄）**、**can1=左臂（夹爪）**
> 腕部相机装在**左臂**（can1），Orbbec DaBai DC1。

## 0. 前置准备

- [ ] 腕部相机已用打印支架固定到**左臂**（采集过程中相机相对法兰不能动）
- [ ] 标定板：`hardware/calib/chessboard_10x7_30mm_A3.pdf` 打印（**A3 横向、100% 缩放**），贴在硬板上保证平整
- [ ] 标定板放在工作区桌面上，无反光、无遮挡
- [ ] 左臂示教开关**关闭**（程序要控制它）；右臂无所谓

> 打完用尺子量 5 个格 = 150.0mm，确认打印比例正确。

## 1. 环境自检（只读，安全）

```bash
ssh piper
cd ~/handeye_calibration
export ORBBEC_SDK_DIR=/home/wjh/orbbec_v1/sdk/OrbbecSDK_v1.10.37
export LD_LIBRARY_PATH=$ORBBEC_SDK_DIR/SDK/lib:$LD_LIBRARY_PATH

# 机械臂
PIPER_ALLOWED_CAN=can0,can1 python3 scripts/robot_check.py --can can1

# 相机
python3 -m drivers.orbbec_camera --check
```

## 2. 采集（30~40 组姿态）

```bash
PIPER_ALLOWED_CAN=can0,can1 python3 scripts/collect.py \
    --config configs/collect_piper.yaml \
    --session data/sessions/session_$(date +%Y%m%d_%H%M)
```

- 需要图形界面看预览（本机桌面终端里跑；没有 DISPLAY 加 `--headless`）
- 每组：把左臂摆到新姿态，**平移和姿态都要有变化**，停稳后采集
- 覆盖建议：4~5 个方位 × 3~4 个高度 × 不同倾角；棋盘始终完整在画面内
- 目标 25~40 个关键帧（脚本会自动筛选）

## 3. 求解 + 验证

```bash
python3 scripts/calibrate.py --session <会话目录> --validate
python3 scripts/validate.py  --session <会话目录>
```

判据（`validation.json`）：

| 指标 | 门限 |
|---|---|
| 留出平移误差 | < 5 mm |
| 留出旋转误差 | < 1° |

## 4. 结果落地

- 求解输出：`results/handeye.yaml`（相机→法兰变换）
- 之后做**工具偏移**（法兰→夹爪中心）和**两点示教**（工位坐标），见 `docs/CALIBRATION.md`
- 标定完成后**不要碰相机固定螺丝**

## 5. 常见问题

| 现象 | 处理 |
|---|---|
| 角点检不到 | 调光、棋盘靠近、确认打印比例 100% |
| 图像与机械臂时间不同步 | 用 `--headless` 降低负载；关闭其他占 CPU 的程序 |
| 残差大 | 剔离群样本 `tools/refine_calibration.py`，或补采姿态 |
| 相机打不开 | `pkill -f orbbec_`，等 2 秒 |
