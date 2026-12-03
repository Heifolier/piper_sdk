"""OpenCV 实时采集窗口：显示 RGB + 棋盘角点 + 采集状态，处理按键。

- 窗口标题：`PiPER Hand-Eye Calibration (Eye-in-Hand)`（CONTRACT 第 4 节）
- 按键：r 录制开关 / s 或空格 手动保存关键帧 / k 立即筛选 / q 或 ESC 退出
- 本模块只做显示与按键分发，**不发送任何机械臂运动指令**。
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

WINDOW_TITLE = "PiPER Hand-Eye Calibration (Eye-in-Hand)"

# 按键 -> 动作（同一动作可绑定多个键）
_KEY_ACTIONS: dict[int, str] = {
    ord("r"): "toggle_record",
    ord("R"): "toggle_record",
    ord("s"): "save_keyframe",
    ord("S"): "save_keyframe",
    32: "save_keyframe",       # 空格
    ord("k"): "select",
    ord("K"): "select",
    ord("q"): "quit",
    ord("Q"): "quit",
    27: "quit",                # ESC
}


@dataclass
class OverlayStatus:
    """叠加显示所需的状态（由 collect.py 每帧填充）。"""

    corners_n: int = 0
    corners_total: int = 70
    recording: bool = False
    recorded_frames: int = 0
    steady: bool | None = None      # None 表示暂无机械臂数据
    sync_dt_ms: float | None = None
    keyframes_saved: int = 0
    fps: float = 0.0
    message: str = ""


class CalibrationViewer:
    """封装 namedWindow/imshow/waitKey，返回抽象动作供采集主循环处理。"""

    def __init__(self, window_title: str = WINDOW_TITLE, poll_ms: int = 1,
                 board_size: tuple[int, int] = (10, 7)) -> None:
        self.window_title = window_title
        self.poll_ms = int(poll_ms)
        self.board_size = (int(board_size[0]), int(board_size[1]))
        self._opened = False

    # ------------------------------------------------------------------
    def open(self) -> "CalibrationViewer":
        """创建窗口。"""
        if not self._opened:
            cv2.namedWindow(self.window_title, cv2.WINDOW_NORMAL)
            self._opened = True
        return self

    def close(self) -> None:
        """销毁窗口（幂等）。"""
        if self._opened:
            try:
                cv2.destroyWindow(self.window_title)
            except cv2.error:
                pass
            self._opened = False

    # ------------------------------------------------------------------
    def show(self, bgr: np.ndarray, corners: np.ndarray | None = None,
             status: OverlayStatus | None = None) -> str | None:
        """显示一帧并处理按键；返回动作名（无按键返回 None）。"""
        if not self._opened:
            self.open()
        canvas = bgr
        if corners is not None and status is not None:
            canvas = _draw_corners(bgr, corners, status.corners_total, self.board_size)
        elif corners is not None:
            canvas = _draw_corners(bgr, corners, int(len(corners)), self.board_size)
        if status is not None:
            canvas = _draw_overlay(canvas, status)
        cv2.imshow(self.window_title, canvas)
        key = cv2.waitKey(self.poll_ms) & 0xFF
        # 用户点窗口关闭按钮时退出。
        # 注意：cv2 4.5.4（Ubuntu apt 版）的 getWindowProperty 常返回 -1（属性不支持），
        # 只有明确返回 0 才判定窗口已被关闭，避免误退出。
        try:
            visible = cv2.getWindowProperty(self.window_title, cv2.WND_PROP_VISIBLE)
        except cv2.error:
            return "quit"
        if visible == 0.0:
            return "quit"
        return _KEY_ACTIONS.get(int(key))

    # ------------------------------------------------------------------
    def wait_for_quit(self) -> bool:
        """阻塞等待 q/ESC 或窗口关闭（用于暂停状态）。"""
        while True:
            key = cv2.waitKey(50) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                return True
            try:
                if cv2.getWindowProperty(self.window_title, cv2.WND_PROP_VISIBLE) == 0.0:
                    return True
            except cv2.error:
                return True


# ---------------------------------------------------------------------------
# 绘制
# ---------------------------------------------------------------------------
def _draw_corners(bgr: np.ndarray, corners: np.ndarray, total: int,
                  board_size: tuple[int, int]) -> np.ndarray:
    """画棋盘角点：70 点连线 + 起点标记。"""
    canvas = bgr.copy()
    pts = np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2)
    if pts.shape[0] == total:
        # drawChessboardCorners 会自动按行列连线
        cv2.drawChessboardCorners(canvas, board_size, pts, True)
    else:
        for point in pts.reshape(-1, 2):
            cv2.circle(canvas, (int(point[0]), int(point[1])), 3, (0, 255, 0), -1)
    if pts.shape[0] > 0:
        first = pts[0].reshape(2)
        cv2.putText(canvas, "0", (int(first[0]) + 4, int(first[1]) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return canvas


def _draw_overlay(bgr: np.ndarray, status: OverlayStatus) -> np.ndarray:
    """绘制左上角状态面板。"""
    canvas = bgr.copy()
    lines = [
        f"corners {status.corners_n}/{status.corners_total}",
        f"rec frames {status.recorded_frames}  [{'REC' if status.recording else 'idle'}]",
        "arm " + ("STEADY" if status.steady else ("MOVING" if status.steady is not None else "N/A")),
        "sync " + (f"{status.sync_dt_ms:.1f} ms" if status.sync_dt_ms is not None else "N/A"),
        f"keyframes {status.keyframes_saved}",
    ]
    if status.fps > 0:
        lines.append(f"fps {status.fps:.1f}")
    if status.message:
        lines.append(status.message)
    # 半透明底板
    line_height = 22
    width = max(cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] for text in lines) + 18
    height = line_height * len(lines) + 10
    overlay = canvas.copy()
    cv2.rectangle(overlay, (8, 8), (8 + width, 8 + height), (0, 0, 0), -1)
    canvas = cv2.addWeighted(overlay, 0.45, canvas, 0.55, 0)
    for index, text in enumerate(lines):
        color = (0, 255, 0)
        if text.startswith("corners") and status.corners_n < status.corners_total:
            color = (0, 200, 255)
        if text.startswith("arm MOVING"):
            color = (0, 165, 255)
        if status.recording and index == 1:
            color = (0, 0, 255)
        if text.startswith("keyframes"):
            color = (255, 200, 0)
        cv2.putText(canvas, text, (16, 30 + index * line_height),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    # 录制指示红点
    if status.recording:
        cv2.circle(canvas, (canvas.shape[1] - 28, 28), 10, (0, 0, 255), -1)
        cv2.putText(canvas, "REC", (canvas.shape[1] - 70, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1, cv2.LINE_AA)
    # 底部按键提示
    hint = "r: rec  s/space: save  k: select  q/ESC: quit"
    cv2.putText(canvas, hint, (12, canvas.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
    return canvas


def overlay_status(**kwargs: object) -> OverlayStatus:
    """便捷构造 OverlayStatus（供测试/外部脚本使用）。"""
    return OverlayStatus(**kwargs)  # type: ignore[arg-type]
