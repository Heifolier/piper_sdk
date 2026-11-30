#!/usr/bin/env python3
"""全自动抓取：识别物体 → 用工具偏移换算末端目标 → 夹取 → 放入纸箱 → 归位。

与「两点抓放脚本 servo_two_point.py」的区别：
- 不再需要人工示教抓取位姿：用 ``configs/tool_offset.yaml`` 里标定好的
  「法兰 → 夹爪夹持中心」偏移 t_E，把视觉测到的物体位置换算成末端目标；
- 自动在多个观测位姿里找同时能看到物体和纸箱的视角；
- 可选 ``--record`` 自动录制腕部视频（mp4）作为 demo 证据。

用法：
    python3 scripts/auto_grasp.py                      # 预演（只规划，不动）
    python3 scripts/auto_grasp.py --record             # 预演 + 录一段视频
    python3 scripts/auto_grasp.py --execute --i-understand --record

安全：全部运动经 ``robot/control.py``（单步 ≤30mm/5°、速度 ≤30%、异常自动回待机）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

HOME = (95.8, -0.4, 183.4)          # 归位位姿
# 观测姿态：标定采集时"俯视桌面"的朝向（该朝向下相机能同时看到桌面物体与纸箱）
SURVEY_RPY = (-118.6, 6.3, -92.2)
SURVEY_POSES = [(150.0, 0.0, 260.0), (100.0, 0.0, 240.0)]
# 投放点：2026-11-26 一次成功投放的实测末端坐标（箱口正上方），比在线视觉估箱更可靠
DROP_POINT = (354.0, 283.0, 298.0)
MAX_STEP_MM = 25.0
MAX_STEP_DEG = 5.0


def rpy_zyx_to_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    rx, ry, rz = np.radians([rx, ry, rz])
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _read_state(dev):
    """兼容 PiperRobot.state() 与 PiperCommander.read_state()。"""
    fn = getattr(dev, "state", None)
    if callable(fn):
        return fn()
    return dev.read_state()


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


# ---------------------------------------------------------------------------
# 分段运动（位置与姿态同时限幅）
# ---------------------------------------------------------------------------
def move_to(arm, target, *, speed: int = 8, max_mm: float = MAX_STEP_MM,
            max_deg: float = MAX_STEP_DEG) -> int:
    """移动到目标位姿：优先**平滑模式**（连续轨迹流），不可用时退回分段模式。"""
    try:
        from robot.smooth import motion_mode

        mode = motion_mode(arm)
        if mode == "servo" and hasattr(arm, "move_pose_servo"):
            arm.move_pose_servo(*[float(v) for v in target], speed_percent=speed)
            return 1
        if mode == "smooth" and hasattr(arm, "move_pose_smooth"):
            arm.move_pose_smooth(*[float(v) for v in target], speed_percent=speed)
            return 1
    except (ImportError, AttributeError, NotImplementedError):
        pass
    cur = np.array(_read_state(arm).pose(), dtype=float)
    tgt = np.array(target, dtype=float)
    d = tgt - cur
    n_pos = int(np.ceil(np.linalg.norm(d[:3]) / max_mm))
    n_rot = int(np.ceil(np.max(np.abs(d[3:])) / max_deg))
    n = max(1, n_pos, n_rot)
    for i in range(1, n + 1):
        p = cur + d * (i / n)
        arm.move_pose(float(p[0]), float(p[1]), float(p[2]),
                      float(p[3]), float(p[4]), float(p[5]), speed_percent=speed)
    return n


# ---------------------------------------------------------------------------
# 感知：找同时能看到物体和纸箱的视角
# ---------------------------------------------------------------------------
def locate(arm, cam, T_EC, cfg_v, dist, image_log_dir=None):
    """用「物理约束」检测器（quick_locate）定位物体与纸箱。

    选它而不是 vision.pipeline 的原因：现场深色干扰物多（线缆/箱子阴影/夹爪/远处桌面），
    基于深度反投影的 z 与水平距离约束能可靠排除误检。
    """
    from quick_locate import find_block, find_box
    from vision.geometry import robot_state_to_base

    intr = cam.intrinsics
    K = np.array([[intr.fx, 0, intr.cx], [0, intr.fy, intr.cy], [0, 0, 1.0]])
    best = None
    for _attempt in range(8):
        frame = cam.read(timeout=2.0)
        if frame is None:
            continue
        bgr, depth = frame[0], frame[1]
        st = _read_state(arm)
        if st is None:
            continue
        T_BE = robot_state_to_base(st)
        block, bmask = find_block(bgr, depth, K, dist, T_BE, T_EC)
        box, _xmask = find_box(bgr, depth, K, dist, T_BE, T_EC, bmask)
        table_z = None
        if block.get("ok"):
            size = block.get("size_mm") or [0, 0, 0]
            # 注意单位：top_xyz_m 是米，size_mm 是毫米
            table_z = block["top_xyz_m"][2] - (float(size[2]) / 1000.0 if len(size) >= 3 else 0.0)
        d = {"object": block, "box": box, "table_z_m": table_z}
        ok_obj = bool(block.get("ok"))
        ok_box = bool(box.get("ok"))
        score = (2 * ok_obj + 2 * ok_box
                 + float(block.get("score") or 0) + float(box.get("score") or 0))
        if best is None or score > best[0]:
            best = (score, d, bgr.copy())
            if image_log_dir:
                os.makedirs(image_log_dir, exist_ok=True)
                cv2.imwrite(os.path.join(image_log_dir, "perceive.jpg"), bgr)
        if ok_obj and ok_box:
            break
        time.sleep(0.25)
    return None if best is None else (best[1], best[2])


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool-offset", default="configs/tool_offset.yaml")
    ap.add_argument("--drop-point", default="configs/drop_point.yaml",
                    help="示教好的投放点（优先于在线视觉）")
    ap.add_argument("--robot-config", default="configs/robot_control.yaml")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--i-understand", action="store_true")
    ap.add_argument("--record", action="store_true", help="录制腕部视频到 debug/auto_grasp/")
    ap.add_argument("--speed", type=int, default=8)
    ap.add_argument("--clearance-mm", type=float, default=130.0)
    ap.add_argument("--drop-offset-mm", type=float, default=45.0)
    ap.add_argument("--retries", type=int, default=9,
                    help="夹取失败后在 ±12mm 网格内重试的次数（容忍工具偏移误差）")
    ap.add_argument("--start-delay", type=float, default=0.0,
                    help="开始运动前等待秒数（给现场录像留启动时间）")
    ap.add_argument("--out", default="debug/auto_grasp")
    args = ap.parse_args()

    if args.execute and not args.i_understand:
        print("[auto] 拒绝执行：需 --execute --i-understand", file=sys.stderr)
        return 2
    if not os.path.exists(args.tool_offset):
        print(f"[auto] 缺少工具偏移标定 {args.tool_offset}；先运行 "
              f"scripts/calibrate_tool.py", file=sys.stderr)
        return 3

    tool = load_yaml(args.tool_offset)
    t_E = np.asarray(tool["tool_offset_end_mm"], dtype=float)
    grasp_rpy = tuple(float(v) for v in tool.get("grasp_rpy_deg", (-149.3, -2.2, -93.3)))
    R_grasp = rpy_zyx_to_matrix(*grasp_rpy)
    print(f"[auto] 工具偏移 t_E={np.round(t_E,1)} mm, 抓取姿态 RPY={np.round(grasp_rpy,1)}")

    from robot import PiperCommander, recover_joint_limits

    dry = not args.execute
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = os.path.join(args.out, f"run_{stamp}")
    os.makedirs(outdir, exist_ok=True)

    with PiperCommander(config=args.robot_config, can="can0", dry_run=dry) as arm:
        arm.connect()
        st = _read_state(arm)
        print(f"[auto] 起始位姿 {np.round(st.pose(),1)} ctrl={st.ctrl_mode}")
        rpy_now = tuple(st.pose()[3:])
        if not dry:
            arm.enable()
            try:
                recover_joint_limits(arm, speed=5)
            except Exception as exc:  # noqa: BLE001
                print(f"[auto] recover: {exc}")
            arm.hold(seconds=0.5, speed=5)

        # ---- 观测：移动到能同时看到物体与纸箱的位姿 ----
        from drivers.depth_camera import DepthCamera
        from vision.config import load_config as load_vision_config
        from vision.geometry import load_handeye

        T_EC = load_handeye("results/handeye.yaml")
        cfg_v = load_vision_config()
        cam = DepthCamera(640, 480, 30)
        intr = cam.start()
        dist = np.array([intr.k1, intr.k2, intr.p1, intr.p2, intr.k3])

        writer = None
        if args.record:
            writer = cv2.VideoWriter(os.path.join(outdir, "wrist.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (640, 480))

        def snap(tag: str, hold_s: float = 0.0) -> None:
            if writer is None:
                return
            t_end = time.time() + max(hold_s, 0.2)
            while time.time() < t_end:
                f = cam.read(timeout=1.0)
                if f is not None:
                    writer.write(f[0])
                time.sleep(0.045)

        try:
            snap("start", 1.0)
            if args.start_delay > 0:
                n = int(args.start_delay)
                for k in range(n, 0, -1):
                    print(f"[auto] 倒计时 {k}s（现场可以开始录像了）", flush=True)
                    time.sleep(1.0)
            # 观测位姿：先尝试当前位姿，再试 HOME / 抬高视角
            survey_poses = [None] + list(SURVEY_POSES)
            found = None
            for k, sp in enumerate(survey_poses):
                if sp is not None:
                    if dry:
                        print(f"[auto] dry-run: 观测位姿 {np.round(sp,1)}（跳过实际移动）")
                    else:
                        try:
                            move_to(arm, (sp[0], sp[1], sp[2], *SURVEY_RPY), speed=args.speed)
                        except Exception as exc:  # noqa: BLE001
                            print(f"[auto] 移动到观测位姿失败: {str(exc)[:70]}")
                            continue
                scene, bgr = locate(arm, cam, T_EC, cfg_v, dist, outdir)
                if scene is None:
                    continue
                ok_o = bool(scene["object"]["ok"])
                _score = float(scene["object"].get("score") or 0.0)
                print(f"[auto] 观测#{k}: object={ok_o} score={_score:.2f}", flush=True)
                if ok_o and float(scene["object"].get("score") or 0.0) >= 0.5:
                    found = scene
                    break
            if found is None:
                print("[auto] 未能检测到目标物体；请调整物体位置/光照", file=sys.stderr)
                return 4

            obj, box = found["object"], found["box"]
            table_z = float(found.get("table_z_m") or 0.0) * 1000.0
            size = obj.get("size_mm") or [80, 80, 50]
            obj_h = float(size[2]) if len(size) >= 3 else 50.0
            top = np.array(obj["top_xyz_m"], dtype=float) * 1000.0
            grasp_pt = np.array([top[0], top[1], table_z + 0.45 * obj_h])
            flange_grasp = grasp_pt - R_grasp @ t_E
            taught_drop = None
            if os.path.exists(args.drop_point):
                try:
                    td = load_yaml(args.drop_point)
                    taught_drop = (float(td["drop_flange"][0]), float(td["drop_flange"][1]),
                                   float(td["drop_flange"][2]))
                except Exception as exc:  # noqa: BLE001
                    print(f"[auto] 读取示教投放点失败: {exc}")
            if taught_drop is not None:
                box_xy = np.array(taught_drop[:2], dtype=float)
                box_top = float(taught_drop[2]) - 45.0
                print(f"[auto] 使用**示教投放点** {np.round(box_xy,1)} z={box_top:.1f}")
            elif box.get("ok") and float(box.get("score") or 0.0) >= 0.4:
                box_xy = np.array(box["center_xyz_m"][:2], dtype=float) * 1000.0
                box_top = float(box["top_z_m"]) * 1000.0
                print(f"[auto] 使用在线检测的纸箱位置 {np.round(box_xy,1)} z={box_top:.1f}")
            else:
                box_xy = np.array(DROP_POINT[:2], dtype=float)
                box_top = float(DROP_POINT[2]) - 45.0
                print("[auto] 纸箱检测不可用，使用常量投放点")
            print(f"[auto] 物体 top={np.round(top,1)} 高={obj_h:.0f}mm 夹持点={np.round(grasp_pt,1)}", flush=True)
            print(f"[auto] 末端抓取目标={np.round(flange_grasp,1)} (RPY {np.round(grasp_rpy,1)})")
            print(f"[auto] 纸箱中心={np.round(box_xy,1)} 箱沿 z={box_top:.1f}")

            # 投放点本身已高于箱沿（示教/常量都是"法兰在箱口上方"），
            # 运输高度只需比投放点再高 40mm，避免爬到不可达的高位触发 0x04。
            drop_z = box_top + args.drop_offset_mm
            approach_z = flange_grasp[2] + args.clearance_mm
            transfer_z = max(approach_z, drop_z + 40.0)
            plan = [
                ("approach", (flange_grasp[0], flange_grasp[1], approach_z, *grasp_rpy)),
                ("descend", (flange_grasp[0], flange_grasp[1], flange_grasp[2], *grasp_rpy)),
                ("lift", (flange_grasp[0], flange_grasp[1], approach_z, *grasp_rpy)),
                ("transport", (box_xy[0], box_xy[1], transfer_z, *grasp_rpy)),
                ("drop", (box_xy[0], box_xy[1], drop_z, *grasp_rpy)),
                ("retract", (box_xy[0], box_xy[1], drop_z + 50.0, *grasp_rpy)),
                ("home", (HOME[0], HOME[1], HOME[2], *SURVEY_RPY)),
            ]
            print(f"[auto] 规划 {len(plan)} 个航点:")
            for name, p in plan:
                print(f"   {name:<10} {np.round(p,1)}")
            with open(os.path.join(outdir, "plan.json"), "w") as fh:
                json.dump({"tool_offset_end_mm": t_E.tolist(), "grasp_rpy": list(grasp_rpy),
                           "object": obj, "box": box, "plan": [[n, list(map(float, p))]
                                                               for n, p in plan]},
                          fh, ensure_ascii=False, indent=2)

            if dry:
                print("[auto] dry-run 结束（未发送运动指令）")
                return 0

            # ---- 执行 ----
            arm.gripper(65.0)               # 先张开
            print("[auto] -> approach")
            move_to(arm, plan[0][1], speed=args.speed); snap("approach", 0.5)
            # 夹取：先按标定值，失败则在 ±offset 网格内重试（容忍 t_E 的小误差）
            offsets = [(0.0, 0.0),
                       (15.0, 0.0), (-15.0, 0.0), (0.0, 15.0), (0.0, -15.0),
                       (25.0, 0.0), (-25.0, 0.0), (0.0, 25.0), (0.0, -25.0),
                       (15.0, 15.0), (-15.0, -15.0), (15.0, -15.0), (-15.0, 15.0)]
            grasped = False
            for attempt in range(min(max(1, args.retries), len(offsets))):
                dx, dy = offsets[attempt]
                tx, ty = flange_grasp[0] + dx, flange_grasp[1] + dy
                print(f"[auto] -> descend (尝试 {attempt + 1}/{min(args.retries, len(offsets))}, "
                      f"偏移 ({dx:+.0f},{dy:+.0f})mm)")
                move_to(arm, (tx, ty, approach_z, *grasp_rpy), speed=args.speed)
                move_to(arm, (tx, ty, flange_grasp[2], *grasp_rpy),
                        speed=max(4, args.speed - 3)); snap("descend", 0.4)
                g = arm.grasp_close(effort=900, timeout_s=3.0)
                print(f"[auto] grasp_close: {g}")
                if g.get("grasped"):
                    grasped = True
                    snap("grasp", 1.0)
                    break
                # 失败：张开、抬起、换下一个偏移
                try:
                    arm.gripper(65.0)
                except Exception:  # noqa: BLE001
                    pass
                move_to(arm, (tx, ty, approach_z, *grasp_rpy), speed=args.speed)
            if not grasped:
                print("[auto] !! 多次尝试仍未夹住，停止（工具偏移可能不准，重跑 calibrate_tool.py）")
                arm.standby(); return 5
            print("[auto] -> lift")
            move_to(arm, plan[2][1], speed=args.speed); snap("lift", 0.4)
            print("[auto] -> transport")
            move_to(arm, plan[3][1], speed=args.speed); snap("transport", 0.4)
            print("[auto] -> drop")
            move_to(arm, plan[4][1], speed=max(4, args.speed - 3)); snap("drop", 0.4)
            print("[auto] -> release")
            try:
                arm.gripper(65.0, effort=900)
            except Exception as exc:  # noqa: BLE001
                print(f"[auto] release warn: {str(exc)[:70]}")
            time.sleep(0.6); snap("release", 1.0)
            print("[auto] -> retract + home")
            move_to(arm, plan[5][1], speed=args.speed)
            move_to(arm, plan[6][1], speed=args.speed)
            arm.standby()
            print("[auto] 完成；视频/规划见", outdir)
        finally:
            if writer is not None:
                writer.release()
            cam.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
