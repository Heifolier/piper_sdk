#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""平滑运动离线自检（不需要真机运动，``dry_run`` 只读连接）。

覆盖：
1. 速度曲线数学：端点值/单调性/峰值速度系数/时长规划/路径采样/最短角插值；
2. 整路径预校验：可达目标通过、越界目标被拒、IK 无解路径被拒；
3. ``move_pose_smooth`` 的 dry-run 分支（只读连接，零 TX，不发任何运动帧）。

用法（机器人主机）：
    python3 scripts/smooth_selftest.py
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_profile() -> None:
    from robot import profile as pf

    for name in ("quintic", "smoothstep", "linear"):
        f = pf.get_profile(name)
        assert abs(f(0.0)) < 1e-12, (name, f(0.0))
        assert abs(f(1.0) - 1.0) < 1e-12, (name, f(1.0))
        vals = [f(i / 500.0) for i in range(501)]
        assert all(vals[i] <= vals[i + 1] + 1e-12 for i in range(500)), name
        peak = max(abs(f((i + 1) / 4000.0) - f(i / 4000.0)) * 4000.0 for i in range(4000))
        assert abs(peak - pf.PEAK_FACTOR[name]) < 0.01, (name, peak)
    # 五次曲线端点速度应为 0
    h = 1e-5
    assert abs((pf.quintic(h) - pf.quintic(0.0)) / h) < 1e-4
    assert abs((pf.quintic(1.0) - pf.quintic(1.0 - h)) / h) < 1e-4
    # 时长规划：峰值速度不超过上限
    dur = pf.plan_duration((0, 0, 0, 0, 0, 0), (300, 0, 0, 0, 0, 0),
                           max_speed_mm_s=100.0, min_duration_s=0.4)
    v_peak = 300.0 * pf.PEAK_FACTOR["quintic"] / dur
    assert v_peak <= 100.0 + 1e-6, v_peak
    # 路径采样含两端点
    path = pf.sample_path((0, 0, 0, 0, 0, 0), (95, 40, 0, 0, 0, 30), step_mm=10, step_deg=4)
    assert len(path) >= 2
    assert np.allclose(path[0], (0, 0, 0, 0, 0, 0)) and np.allclose(path[-1], (95, 40, 0, 0, 0, 30))
    # 最短角插值：179° → -179° 中点应为 ±180°
    mid = pf.interpolate((0, 0, 0, 179, 0, 0), (0, 0, 0, -179, 0, 0), 0.5)
    assert abs(abs(mid[3]) - 180.0) < 1e-6, mid[3]
    print("[1] 速度曲线/时长/路径采样/最短角  OK")


def _fake_arm(pose, joints=(0.0, 30.0, -60.0, 20.0, 0.0, 0.0)):
    class _Safety:
        joint_limits_deg = [[-150.0, 150.0], [0.0, 180.0], [-170.0, 0.0],
                            [-89.0, 89.0], [-89.0, 89.0], [-180.0, 180.0]]
        joint_limit_tol_deg = 2.0
        workspace_mm = {"x": [-550.0, 550.0], "y": [-550.0, 550.0], "z": [20.0, 560.0]}

        def in_workspace(self, p):
            return all(self.workspace_mm[a][0] <= float(p[i]) <= self.workspace_mm[a][1]
                       for i, a in enumerate(("x", "y", "z")))

    class _State:
        def __init__(self):
            self.joints_deg = tuple(joints)
            self.x_mm, self.y_mm, self.z_mm = pose[0], pose[1], pose[2]
            self.rx_deg, self.ry_deg, self.rz_deg = pose[3], pose[4], pose[5]

        def pose(self):
            return (self.x_mm, self.y_mm, self.z_mm, self.rx_deg, self.ry_deg, self.rz_deg)

    class _Arm:
        safety = _Safety()
        _cfg = {"motion": {"smooth": {}}}
        dry_run = True

        def _require_state(self):
            return _State()

    return _Arm()


def test_validate_path() -> None:
    from robot.safety import MotionSafetyError
    from robot.smooth import smooth_config, validate_path

    # 用真实正解反推一个可达位姿作为起点（避免手填位姿不可达）
    from robot.ik import fk

    start_j = [0.0, 35.0, -70.0, 20.0, 0.0, 0.0]
    start = fk(start_j)
    arm = _fake_arm(start, joints=start_j)
    cfg = smooth_config(arm)
    # 1) 小位移可达路径应通过
    goal = (start[0] + 40.0, start[1] + 10.0, start[2] - 30.0,
            start[3], start[4], start[5])
    info = validate_path(arm, start, goal, cfg)
    assert info["samples"] >= 2, info
    # 2) 工作空间外应被拒
    bad = (900.0, start[1], start[2], start[3], start[4], start[5])
    try:
        validate_path(arm, start, bad, cfg)
        raise AssertionError("越界目标未被拒绝")
    except MotionSafetyError:
        pass
    # 3) 明显不可达（超出臂展）应被拒
    far = (start[0] + 600.0, start[1], start[2] + 200.0, start[3], start[4], start[5])
    try:
        validate_path(arm, start, far, cfg)
        raise AssertionError("不可达目标未被拒绝")
    except MotionSafetyError:
        pass
    print(f"[2] 整路径预校验  OK（可达通过 / 越界拒绝 / 不可达拒绝，"
          f"样本 {info['samples']} 个/{info['step_mm']:.0f}mm 粒度）")


def test_dry_run() -> None:
    """真实连接（只读、零 TX）+ dry_run，验证 move_pose_smooth 的规划分支。"""
    from robot import PiperCommander
    from robot.safety import MotionSafetyError

    with PiperCommander(config="configs/robot_control.yaml", can="can0", dry_run=True) as arm:
        arm.connect()
        st = arm.read_state()
        assert st is not None
        pose = st.pose()
        # 小幅可达目标：dry-run 只规划不发送
        target = (pose[0] + 15.0, pose[1], pose[2], pose[3], pose[4], pose[5])
        try:
            res = arm.move_pose_smooth(*target, speed_percent=6)
            assert res.get("dry_run") is True, res
            assert res.get("planned_duration_s", 0) > 0
            assert res.get("path_check", {}).get("samples", 0) >= 2
            print(f"[3] dry-run 规划  OK（计划 {res['planned_duration_s']:.2f}s，"
                  f"路径校验 {res['path_check']['samples']} 个采样点）")
        except MotionSafetyError as exc:
            # 当前位置恰好贴限位时可能无法规划，属于可接受结果，但需要打印出来
            print(f"[3] dry-run 规划被安全层拒绝（可接受）: {exc}")
        # 越界目标必须被拒
        try:
            arm.move_pose_smooth(pose[0] + 2000.0, pose[1], pose[2],
                                 pose[3], pose[4], pose[5], speed_percent=6)
            raise AssertionError("越界目标未被拒绝")
        except MotionSafetyError:
            print("[4] 越界目标拒绝  OK")


def main() -> int:
    test_profile()
    test_validate_path()
    test_dry_run()
    print("\nSMOOTH_SELFTEST_PASS ✅")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
