#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""两点式抓放（位置伺服）：你给「抓取位」和「放置位」两个位姿，脚本直接执行。

不用视觉、不用大模型，纯位置伺服 + 安全层：适合固定工位、可复现演示。

流程：
    张开夹爪 → 抓取位上方预接近 → 下降到抓取位 → 夹紧（堵转判成功）
    → 抬升 → 放置位上方 → 下降到放置位 → 张开 → 抬升 → （可选）回位

位姿格式：基座坐标系 (x, y, z, rx, ry, rz)，单位 mm / deg，RPY 为 ZYX 内旋，
与机械臂反馈一致。

用法：
    # 1) 读数：把当前末端位姿打印出来（可现场拖动/示教后取点）
    python3 scripts/servo_two_point.py --capture

    # 2) 只规划不执行（安全自检）
    python3 scripts/servo_two_point.py --grasp 300,50,150,-150,-2,-93 \\
                                        --drop 380,300,200,-150,-2,-93 --dry-run

    # 3) 真机执行
    python3 scripts/servo_two_point.py --grasp ... --drop ... --execute --i-understand

    # 也可以写在 configs/servo_points.yaml 里，直接跑
    python3 scripts/servo_two_point.py --execute --i-understand

输出：debug/servo_points/run_<ts>.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULT_POINTS = "configs/servo_points.yaml"


def parse_pose(text: str) -> tuple[float, ...]:
    vals = [float(v) for v in str(text).replace("，", ",").split(",")]
    if len(vals) != 6:
        raise argparse.ArgumentTypeError("位姿需要 6 个数：x,y,z,rx,ry,rz")
    return tuple(vals)


def load_points(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def fmt(pose) -> str:
    return "(" + ", ".join(f"{float(v):.1f}" for v in pose[:6]) + ")"


def _analyse_stops(samples: list, v_thresh: float = 5.0, min_dur: float = 0.15) -> dict:
    """用 200Hz 反馈统计整段流程里的"完全停住"次数与位置。"""
    import numpy as np

    if len(samples) < 100:
        return {"error": "样本不足"}
    ns = np.array([s[0] for s in samples], dtype=np.int64)
    P = np.array([[s[1], s[2], s[3]] for s in samples])
    keep = np.concatenate(([True], np.diff(ns) > 0))
    ns, P = ns[keep], P[keep]
    t = (ns - ns[0]).astype(float) * 1e-9
    dt = np.diff(t)
    ok = dt > 1e-9
    t_i = t[:-1][ok]
    v = np.linalg.norm(np.diff(P, axis=0)[ok], axis=1) / dt[ok]
    moving = v > v_thresh
    if not moving.any():
        return {"error": "未检测到运动"}
    i0, i1 = int(np.nonzero(moving)[0][0]), int(np.nonzero(moving)[0][-1])
    seg_t, seg_v = t_i[i0:i1], v[i0:i1]
    stops = []
    i = 0
    while i < len(seg_v):
        if seg_v[i] <= v_thresh:
            j = i
            while j < len(seg_v) and seg_v[j] <= v_thresh:
                j += 1
            dur = float(seg_t[j - 1] - seg_t[i])
            if dur >= min_dur:
                stops.append({"t_s": round(float(seg_t[i]), 2), "dur_s": round(dur, 2)})
            i = j
        else:
            i += 1
    total = float(seg_t[-1] - seg_t[0]) if len(seg_t) else 0.0
    moving_time = float(np.sum(seg_v > v_thresh) * np.median(dt))
    return {
        "total_s": round(total, 2),
        "moving_s": round(moving_time, 2),
        "stop_count": len(stops),
        "stops": stops[:20],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", default=DEFAULT_POINTS)
    ap.add_argument("--grasp", type=parse_pose, default=None,
                    help="抓取位姿 x,y,z,rx,ry,rz（mm/deg）")
    ap.add_argument("--drop", type=parse_pose, default=None,
                    help="放置位姿 x,y,z,rx,ry,rz（mm/deg）")
    ap.add_argument("--approach-mm", type=float, default=None, help="抓取/放置前上方预接近高度")
    ap.add_argument("--lift-mm", type=float, default=None, help="夹住后抬升高度")
    ap.add_argument("--speed", type=int, default=None, help="速度百分比（建议 15~25）")
    ap.add_argument("--capture", action="store_true", help="打印当前末端位姿后退出")
    ap.add_argument("--dry-run", action="store_true", help="只规划校验，不发送运动")
    ap.add_argument("--execute", action="store_true", help="真机执行")
    ap.add_argument("--i-understand", action="store_true", help="确认真机运动风险")
    ap.add_argument("--out", default="debug/servo_points")
    ap.add_argument("--record", action="store_true", help="用腕部相机同步录像（12.5fps）")
    ap.add_argument("--measure", action="store_true", help="200Hz 采样并统计全程停顿次数")
    ap.add_argument("--mode", choices=["traj", "servo"], default="traj",
                    help="traj=连续轨迹（默认，中间点不停）/ servo=逐点位置伺服")
    ap.add_argument("--no-grip", action="store_true",
                    help="只走运动轨迹、不操作夹爪（用于单纯测量停顿）")
    args = ap.parse_args()

    cfgp = load_points(args.points)
    grasp = args.grasp or (tuple(cfgp["grasp"]) if cfgp.get("grasp") else None)
    drop = args.drop or (tuple(cfgp["drop"]) if cfgp.get("drop") else None)
    approach = float(args.approach_mm if args.approach_mm is not None
                     else cfgp.get("approach_mm", 60.0))
    lift = float(args.lift_mm if args.lift_mm is not None else cfgp.get("lift_mm", 80.0))
    speed = int(args.speed if args.speed is not None else cfgp.get("speed_percent", 20))
    home = cfgp.get("home")
    grip_open = float(cfgp.get("grip_open_mm", 65.0))
    grip_effort = int(cfgp.get("grip_effort", 900))

    if args.capture:
        from piper_sdk import C_PiperInterface_V2
        p = C_PiperInterface_V2(can_name="can0")
        p.ConnectPort(piper_init=False)
        time.sleep(0.8)
        e = p.GetArmEndPoseMsgs().end_pose
        g = p.GetArmGripperMsgs().gripper_state
        js = p.GetArmJointMsgs().joint_state
        pose = [e.X_axis / 1000.0, e.Y_axis / 1000.0, e.Z_axis / 1000.0,
                e.RX_axis / 1000.0, e.RY_axis / 1000.0, e.RZ_axis / 1000.0]
        print("当前末端位姿 (x,y,z,rx,ry,rz) mm/deg:")
        print("  " + ", ".join(f"{v:.1f}" for v in pose))
        print("可直接粘贴：--grasp " + ",".join(f"{v:.1f}" for v in pose))
        print("关节角(deg):", [round(v / 1000.0, 1) for v in (
            js.joint_1, js.joint_2, js.joint_3, js.joint_4, js.joint_5, js.joint_6)])
        print("夹爪开口(mm):", round(g.grippers_angle / 1000.0, 1))
        return 0

    if grasp is None or drop is None:
        print("缺少抓取位/放置位：用 --grasp/--drop 指定，或写进 configs/servo_points.yaml",
              file=sys.stderr)
        return 2
    if args.execute and not args.i_understand:
        print("拒绝执行：真机运动需 --execute --i-understand", file=sys.stderr)
        return 2
    dry = not args.execute
    os.makedirs(args.out, exist_ok=True)

    from robot import PiperCommander

    above_grasp = (grasp[0], grasp[1], grasp[2] + approach, *grasp[3:6])
    lifted = (grasp[0], grasp[1], grasp[2] + lift, *grasp[3:6])
    above_drop = (drop[0], drop[1], drop[2] + approach, *drop[3:6])
    after_drop = (drop[0], drop[1], drop[2] + lift, *drop[3:6])

    record = {
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": "position_servo", "dry_run": dry, "speed_percent": speed,
        "grasp": list(grasp), "drop": list(drop),
        "approach_mm": approach, "lift_mm": lift, "steps": [],
    }
    print(f"[servo] 抓取位 {fmt(grasp)}  放置位 {fmt(drop)}")
    print(f"[servo] 预接近 {approach:.0f}mm  抬升 {lift:.0f}mm  速度 {speed}%  "
          f"dry_run={dry}", flush=True)

    _rc = load_points("configs/robot_control.yaml")
    _sv = ((_rc.get("motion") or {}).get("servo") or {})
    MAX_SEG_MM = float(_sv.get("max_step_mm", 300.0)) * 0.95   # 留 5% 余量
    MAX_SEG_DEG = float(_sv.get("max_step_deg", 45.0)) * 0.9
    virtual = {"pose": None}

    def _cur_pose(arm, dry: bool):
        if dry:
            if virtual["pose"] is None:
                st = arm.read_state()
                virtual["pose"] = tuple(float(v) for v in st.pose())
            return virtual["pose"]
        return tuple(float(v) for v in arm.read_state().pose())

    def step(arm, name: str, target, note: str = "") -> None:
        """把目标按 ≤85mm/18° 切成若干段，每段一次位置伺服。"""
        cur = _cur_pose(arm, dry)
        tgt = [float(v) for v in target]
        import math
        import numpy as np
        d = np.asarray(tgt) - np.asarray(cur)
        n = max(1,
                int(math.ceil(float(np.linalg.norm(d[:3])) / MAX_SEG_MM)),
                int(math.ceil(float(np.max(np.abs(d[3:]))) / MAX_SEG_DEG)))
        prev = list(cur)
        if cam_thread is not None:
            state["text"] = f"servo {name}"
        for k in range(1, n + 1):
            w = k / n
            point = [cur[i] + d[i] * w for i in range(6)]
            t0 = time.monotonic()
            if dry:
                # dry-run：不发送运动，只做与实机相同的两类校验
                #   ① 单段增量不超过位置伺服上限；② 整条路径（10mm 网格）工作空间/IK/限位
                from robot.smooth import smooth_config, validate_path
                from robot.safety import MotionSafetyError
                from robot.ik import pose_delta
                dp, dr = pose_delta(prev, point)
                scfg = smooth_config(arm)
                lim_mm = float((arm._cfg.get("motion", {}).get("servo", {}) or {})
                               .get("max_step_mm", 90.0))
                lim_deg = float((arm._cfg.get("motion", {}).get("servo", {}) or {})
                                .get("max_step_deg", 20.0))
                if dp > lim_mm or dr > lim_deg:
                    raise MotionSafetyError(
                        f"段 {name} 增量 {dp:.1f}mm/{dr:.1f}° 超过伺服上限 "
                        f"{lim_mm:.0f}mm/{lim_deg:.0f}°")
                plan = validate_path(arm, cur, point, scfg)
                res = {"delta_mm": round(dp, 2), "delta_deg": round(dr, 2),
                       "path_check": plan, "dry_run": True}
                dt = time.monotonic() - t0
                virtual["pose"] = tuple(point)
                time.sleep(0.02)
            else:
                res = arm.move_pose_servo(*point, speed_percent=speed)
                dt = time.monotonic() - t0
            prev = point
            record["steps"].append({
                "name": f"{name}" + (f"[{k}/{n}]" if n > 1 else ""),
                "target": [round(float(v), 2) for v in point],
                "elapsed_s": round(dt, 3),
                "delta_mm": res.get("delta_mm"), "delta_deg": res.get("delta_deg"),
                "path_samples": (res.get("path_check") or {}).get("samples"),
                "note": note,
            })
            print(f"[servo] {name:14s}{f'[{k}/{n}]' if n > 1 else '':6s} -> "
                  f"{fmt(point)}  {dt:.2f}s  位移 {res.get('delta_mm')}mm {note}", flush=True)

    samples: list = []
    stop_ev_m = None
    sampler_thread = None

    cam_thread = None
    if args.record and not dry:
        import threading
        import cv2
        from drivers.depth_camera import DepthCamera
        os.makedirs(args.out, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        video_path = os.path.join(args.out, f"run_{ts}.mp4")
        state = {"text": "servo start"}
        stop_ev = threading.Event()

        def _record_loop() -> None:
            cam = DepthCamera(640, 480, 30)
            cam.start()
            writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                     12.5, (640, 480))
            try:
                while not stop_ev.is_set():
                    fr = cam.read(timeout=1.0)
                    if fr is None:
                        continue
                    img = fr[0].copy()
                    cv2.putText(img, state["text"], (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                                0.55, (0, 255, 0), 2, cv2.LINE_AA)
                    writer.write(img)
            finally:
                writer.release()
                cam.stop()

        cam_thread = threading.Thread(target=_record_loop, daemon=True)
        cam_thread.start()
        record["video"] = video_path
        print(f"[servo] 腕部相机录像 -> {video_path}", flush=True)
        time.sleep(0.5)

    with PiperCommander(config="configs/robot_control.yaml", can="can0", dry_run=dry) as arm:
        arm.connect()
        if args.measure and not dry:
            import threading as _th

            stop_ev_m = _th.Event()

            def _sample_loop() -> None:
                while not stop_ev_m.is_set():
                    st = arm.read_state()
                    if st is not None:
                        samples.append((int(st.host_ns), st.x_mm, st.y_mm, st.z_mm))
                    time.sleep(0.005)

            sampler_thread = _th.Thread(target=_sample_loop, daemon=True)
            sampler_thread.start()
        if not dry:
            arm.reset_abort()
            arm.enable()
            arm.hold(seconds=0.5, speed=speed)
        no_grip = bool(args.no_grip)
        # 1) 张开夹爪
        if not dry and not no_grip:
            arm.gripper(grip_open)
            time.sleep(0.4)

        if args.mode == "traj":
            from robot.trajectory import Waypoint

            def _wp(name: str, pose, stop: bool):
                return Waypoint(tuple(float(v) for v in pose), stop=stop, label=name)

            def _traj(name: str, wps, note: str = "") -> None:
                if cam_thread is not None:
                    state["text"] = f"{name}"
                t0 = time.monotonic()
                res = arm.move_trajectory(wps, speed_percent=speed)
                dt = time.monotonic() - t0
                record["steps"].append({
                    "name": name, "mode": "trajectory",
                    "waypoints": [w.label for w in wps],
                    "elapsed_s": round(dt, 3),
                    "planned_s": res.get("planned_duration_s"),
                    "max_follow_dev_mm": res.get("max_follow_dev_mm"),
                    "final_error_mm": res.get("final_error_mm"),
                    "path_meta": res.get("path_meta"), "note": note,
                })
                print(f"[servo] {name:14s} 连续轨迹 {len(wps)} 点  {dt:.2f}s "
                      f"计划 {res.get('planned_duration_s')}s "
                      f"跟随偏差 {res.get('max_follow_dev_mm')}mm "
                      f"终点误差 {res.get('final_error_mm')}mm", flush=True)

            cur_pose = tuple(float(v) for v in arm.read_state().pose())
            # 阶段1：当前位置 → 抓取位上方 → 抓取位（只在此停）
            _traj("to_grasp", [
                _wp("start", cur_pose, False),
                _wp("above_grasp", above_grasp, False),
                _wp("grasp", grasp, True),
            ])
            if not dry and not no_grip:
                g = arm.grasp_close(effort=grip_effort, timeout_s=3.0)
                record["grasp_result"] = g
                print(f"[servo] 夹取结果: {g}", flush=True)
                if not g.get("grasped"):
                    print("[servo] 未夹住 → 抬升后结束", flush=True)
                    _traj("lift_empty", [
                        _wp("grasp", grasp, True), _wp("lift", lifted, True)])
                    arm.standby()
                    return 3
            # 阶段2：抓取位 → 抬升 → 放置位上方 → 放置位（只在此停）
            _traj("to_drop", [
                _wp("grasp", grasp, True),
                _wp("lift", lifted, False),
                _wp("above_drop", above_drop, False),
                _wp("drop", drop, True),
            ])
            if not dry and not no_grip:
                arm.gripper(grip_open)
                time.sleep(0.5)
                print("[servo] 已张开夹爪（放置）", flush=True)
            # 阶段3：放置位 → 抬升离开
            _traj("leave", [_wp("drop", drop, True), _wp("after_drop", after_drop, True)])
            if not dry:
                arm.standby()
            if cam_thread is not None:
                state["text"] = "servo done"
        if args.mode == "servo":
            # ---- 逐点位置伺服模式（旧行为，仅用于对比）----
            # 2) 抓取
            step(arm, "above_grasp", above_grasp)
            step(arm, "descend_grasp", grasp)
            if not dry and not no_grip:
                g = arm.grasp_close(effort=grip_effort, timeout_s=3.0)
                record["grasp_result"] = g
                print(f"[servo] 夹取结果: {g}", flush=True)
                if not g.get("grasped"):
                    print("[servo] 未夹住 → 抬起并结束", flush=True)
                    step(arm, "lift_empty", lifted)
                    arm.standby()
                    return 3
            step(arm, "lift", lifted)
            # 3) 放置
            step(arm, "above_drop", above_drop)
            step(arm, "descend_drop", drop)
            if not dry and not no_grip:
                arm.gripper(grip_open)
                time.sleep(0.5)
                print("[servo] 已张开夹爪（放置）", flush=True)
            step(arm, "after_drop", after_drop)
            if home:
                step(arm, "home", tuple(home))
            if not dry:
                arm.standby()
        record["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")

    if stop_ev_m is not None:
        stop_ev_m.set()
        if sampler_thread is not None:
            sampler_thread.join(timeout=2.0)
        stops = _analyse_stops(samples)
        record["motion_analysis"] = stops
        print(f"[servo] 全程统计: {stops}", flush=True)
    if cam_thread is not None:
        state["text"] = "servo done"
        time.sleep(0.3)
        stop_ev.set()
        cam_thread.join(timeout=3.0)
        print("[servo] 录像已保存", flush=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(args.out, f"run_{stamp}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(record, fh, ensure_ascii=False, indent=2)
    print(f"[servo] 完成，记录: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
