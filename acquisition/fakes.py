"""假驱动与合成数据：无硬件环境下验证采集/筛选全链路。

- `CameraFrame` / `CameraIntrinsics` / `RobotState`：优先复用 drivers 里的真实
  dataclass；驱动尚未落地时用字段完全一致的本地定义兜底（不改动 drivers/**）。
- `render_chessboard`：按针孔模型渲染 10x7 棋盘（30 mm 方格），可指定姿态/距离/模糊，
  用于生成“物理上自洽”的合成图像，供 --selftest 使用。
- `FakeCamera` / `FakeArm`：实现与 CONTRACT 第 1、2 节相同的调用签名，用于端到端自测。
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

# ---------------------------------------------------------------------------
# 数据类型：真实驱动优先，未就绪时本地兜底（字段与 CONTRACT 完全一致）
# ---------------------------------------------------------------------------
try:  # pragma: no cover - 取决于 drivers 是否已落地
    from drivers.orbbec_camera import CameraFrame, CameraIntrinsics  # type: ignore

    CAMERA_TYPES_FROM_DRIVER = True
except Exception:  # noqa: BLE001 - 驱动可能尚未落地/导入失败
    CAMERA_TYPES_FROM_DRIVER = False

    @dataclass
    class CameraIntrinsics:  # type: ignore[no-redef]
        """相机内参（假驱动兜底版本）。"""

        width: int
        height: int
        fx: float
        fy: float
        cx: float
        cy: float
        distortion_model: str = "None"
        k1: float = 0.0
        k2: float = 0.0
        p1: float = 0.0
        p2: float = 0.0
        k3: float = 0.0
        raw: dict = field(default_factory=dict)

    @dataclass
    class CameraFrame:  # type: ignore[no-redef]
        """单帧图像（假驱动兜底版本）。"""

        bgr: np.ndarray
        host_ns: int
        dev_ts_us: int
        width: int
        height: int
        seq: int


try:  # pragma: no cover - 取决于 drivers 是否已落地
    from drivers.piper_robot import RobotState  # type: ignore

    ROBOT_STATE_FROM_DRIVER = True
except Exception:  # noqa: BLE001 - 驱动可能尚未落地/导入失败
    ROBOT_STATE_FROM_DRIVER = False

    @dataclass
    class RobotState:  # type: ignore[no-redef]
        """机械臂单次只读采样（假驱动兜底版本）。"""

        host_ns: int
        joints_deg: tuple[float, ...]
        x_mm: float
        y_mm: float
        z_mm: float
        rx_deg: float
        ry_deg: float
        rz_deg: float
        gripper_mm: float | None = None
        ctrl_mode: int = 2
        arm_status: int = 0
        motion_status: int = 0


# 合成棋盘参数：与 CONTRACT 一致（10x7 内角点、30 mm 方格）
BOARD_COLS = 10
BOARD_ROWS = 7
SQUARE_M = 0.030
# 渲染用棋盘图：11x8 个方格 + 白边
_SQ_PX = 40
_BORDER_PX = 36


def make_intrinsics(width: int = 640, height: int = 480, fx: float = 600.0,
                    fy: float | None = None, cx: float | None = None,
                    cy: float | None = None) -> "CameraIntrinsics":
    """构造与真实驱动等价的内参对象（默认近似 640x480 工业相机）。"""
    return CameraIntrinsics(
        width=width,
        height=height,
        fx=fx,
        fy=fx if fy is None else fy,
        cx=(width / 2.0) if cx is None else cx,
        cy=(height / 2.0) if cy is None else cy,
        distortion_model="None",
        raw={"source": "fakes"},
    )


def make_camera_frame(bgr: np.ndarray, host_ns: int, dev_ts_us: int, seq: int) -> "CameraFrame":
    """构造与真实驱动等价的图像帧对象。"""
    height, width = bgr.shape[:2]
    return CameraFrame(
        bgr=bgr, host_ns=host_ns, dev_ts_us=dev_ts_us,
        width=int(width), height=int(height), seq=int(seq),
    )


def make_robot_state(host_ns: int, joints_deg: Sequence[float], pose: Sequence[float],
                     gripper_mm: float | None = 0.0, ctrl_mode: int = 2,
                     arm_status: int = 0, motion_status: int = 0) -> "RobotState":
    """构造与真实驱动等价的机械臂样本。"""
    joints = tuple(float(v) for v in joints_deg)
    if len(joints) != 6:
        raise ValueError(f"joints_deg 必须是 6 维，收到 {len(joints)}")
    x, y, z, rx, ry, rz = (float(v) for v in pose)
    return RobotState(
        host_ns=int(host_ns), joints_deg=joints, x_mm=x, y_mm=y, z_mm=z,
        rx_deg=rx, ry_deg=ry, rz_deg=rz, gripper_mm=gripper_mm,
        ctrl_mode=ctrl_mode, arm_status=arm_status, motion_status=motion_status,
    )


def _canonical_board() -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """生成标准棋盘图（白底、左上角黑格）并返回外框像素坐标。"""
    cols_sq, rows_sq = BOARD_COLS + 1, BOARD_ROWS + 1
    width = cols_sq * _SQ_PX + 2 * _BORDER_PX
    height = rows_sq * _SQ_PX + 2 * _BORDER_PX
    img = np.full((height, width), 255, np.uint8)
    for row in range(rows_sq):
        for col in range(cols_sq):
            if (row + col) % 2 == 0:
                y0 = _BORDER_PX + row * _SQ_PX
                x0 = _BORDER_PX + col * _SQ_PX
                img[y0:y0 + _SQ_PX, x0:x0 + _SQ_PX] = 0
    outer = (
        float(_BORDER_PX),
        float(_BORDER_PX),
        float(_BORDER_PX + cols_sq * _SQ_PX),  # x 右边界
        float(_BORDER_PX + rows_sq * _SQ_PX),  # y 下边界
    )
    return img, outer


def render_chessboard(intrinsics: "CameraIntrinsics", rvec: Sequence[float],
                      tvec_m: Sequence[float], blur_px: int = 0,
                      background: int = 110, margin_out: bool = False) -> np.ndarray:
    """按针孔投影 + 透视变换渲染一张棋盘图像（BGR, uint8）。

    参数
    ----
    intrinsics : 相机内参，用于把棋盘板面投影到图像。
    rvec       : 棋盘相对相机的旋转向量（轴角，度）。
    tvec_m     : 棋盘相对相机的平移（米）。
    blur_px    : >0 时施加运动模糊（模拟拖影/失焦）。
    margin_out : True 时把棋盘推出画面，制造“角点不完整”的帧。
    """
    board_img, outer = _canonical_board()
    width, height = intrinsics.width, intrinsics.height
    board_w_m = (BOARD_COLS + 1) * SQUARE_M
    board_h_m = (BOARD_ROWS + 1) * SQUARE_M

    rot_mat, _ = _rodrigues_rvec(np.radians(np.asarray(rvec, dtype=np.float64)))
    tvec = np.asarray(tvec_m, dtype=np.float64).reshape(3)
    # 板面 4 个外框角点（板坐标系：x 向右、y 向下、z 朝相机）
    board_corners = np.array([
        [0.0, 0.0, 0.0],
        [board_w_m, 0.0, 0.0],
        [board_w_m, board_h_m, 0.0],
        [0.0, board_h_m, 0.0],
    ])
    cam_pts = (rot_mat @ board_corners.T).T + tvec
    if np.any(cam_pts[:, 2] <= 1e-3):
        raise ValueError("棋盘必须在相机前方（tvec z > 0）")
    fx, fy, cx, cy = intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy
    proj = np.stack([
        fx * cam_pts[:, 0] / cam_pts[:, 2] + cx,
        fy * cam_pts[:, 1] / cam_pts[:, 2] + cy,
    ], axis=1)
    if margin_out:
        proj[:, 0] += width * 0.55  # 推出去，让部分角点落到画面外

    src = np.array([
        [outer[0], outer[1]],
        [outer[2], outer[1]],
        [outer[2], outer[3]],
        [outer[0], outer[3]],
    ], dtype=np.float32)
    dst = proj.astype(np.float32)
    homography = _perspective_transform(src, dst)
    warped = _warp_perspective(board_img, homography, (width, height))
    mask = _warp_perspective(np.full(board_img.shape, 255, np.uint8), homography, (width, height))

    rng = np.random.default_rng(12345)
    canvas = np.full((height, width, 3), background, np.uint8)
    canvas = np.clip(canvas.astype(np.int16) + rng.integers(-8, 9, canvas.shape), 0, 255).astype(np.uint8)
    warped_bgr = np.repeat(warped[:, :, None], 3, axis=2)
    canvas[mask > 0] = warped_bgr[mask > 0]
    if blur_px > 0:
        canvas = _motion_blur(canvas, blur_px)
    return canvas


# ---------------------------------------------------------------------------
# 极简 numpy 版 OpenCV 几何函数（避免 fakes 依赖 cv2，便于离线生成数据）
# ---------------------------------------------------------------------------
def _rodrigues_rvec(rvec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """轴角向量 -> 旋转矩阵。"""
    angle = float(np.linalg.norm(rvec))
    if angle < 1e-12:
        return np.eye(3), np.zeros(3)
    axis = rvec / angle
    kx, ky, kz = axis
    skew = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]])
    rot = np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)
    return rot, axis


def _perspective_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """由 4 点对应求 3x3 单应矩阵。"""
    mat = []
    for (x, y), (u, v) in zip(src, dst):
        mat.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, -u])
        mat.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, -v])
    _, _, vh = np.linalg.svd(np.asarray(mat, dtype=np.float64))
    return (vh[-1] / vh[-1, -1]).reshape(3, 3)


def _warp_perspective(img: np.ndarray, homography: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """最近邻反向映射 warpPerspective（仅用于合成数据，速度优先）。"""
    width, height = size
    inv = np.linalg.inv(homography)
    grid_y, grid_x = np.mgrid[0:height, 0:width]
    ones = np.ones_like(grid_x, dtype=np.float64)
    coords = np.stack([grid_x.astype(np.float64), grid_y.astype(np.float64), ones], axis=0).reshape(3, -1)
    mapped = inv @ coords
    src_x = np.rint(mapped[0] / mapped[2]).astype(np.int32)
    src_y = np.rint(mapped[1] / mapped[2]).astype(np.int32)
    valid = (src_x >= 0) & (src_x < img.shape[1]) & (src_y >= 0) & (src_y < img.shape[0])
    out = np.zeros((height * width,), dtype=img.dtype)
    out[valid] = img[src_y[valid], src_x[valid]]
    return out.reshape(height, width)


def _motion_blur(img: np.ndarray, length: int) -> np.ndarray:
    """方向性运动模糊（简单可分离盒式累加近似）。"""
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2, :] = 1.0 / length
    out = np.zeros(img.shape, dtype=np.float32)
    pad = length // 2
    padded = np.pad(img.astype(np.float32), ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    for i in range(length):
        for j in range(length):
            if kernel[i, j]:
                out += padded[i:i + img.shape[0], j:j + img.shape[1]] * kernel[i, j]
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 假相机：与 CONTRACT 第 1 节签名一致
# ---------------------------------------------------------------------------
class FakeCamera:
    """假相机：循环播放预生成的图像序列，`host_ns` 用 time.monotonic_ns()。"""

    def __init__(self, width: int = 640, height: int = 480, fps: float = 30.0,
                 images: Sequence[np.ndarray] | None = None,
                 intrinsics: "CameraIntrinsics" | None = None) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.intrinsics = intrinsics if intrinsics is not None else make_intrinsics(width, height)
        self._images = list(images) if images else []
        self._started = False
        self._seq = 0
        self._next_ns = 0
        self._lock = threading.Lock()
        if not self._images:
            self._images = [render_chessboard(self.intrinsics, (180.0, 0.0, 0.0),
                                              (0.02, 0.02, 0.55))]

    def start(self) -> None:
        """启动假相机（不抛错）。"""
        with self._lock:
            self._started = True
            self._next_ns = time.monotonic_ns()

    def read(self, timeout: float = 1.0) -> "CameraFrame" | None:
        """按 fps 限速返回下一帧；停止后返回 None。"""
        if not self._started:
            raise RuntimeError("FakeCamera 未 start()")
        now = time.monotonic_ns()
        wait_ns = self._next_ns - now
        if wait_ns > 0:
            time.sleep(min(wait_ns / 1e9, max(timeout, 0.0)))
        with self._lock:
            if not self._started:
                return None
            img = self._images[self._seq % len(self._images)]
            frame = make_camera_frame(img, time.monotonic_ns(), time.monotonic_ns() // 1000, self._seq)
            self._seq += 1
            self._next_ns = time.monotonic_ns() + int(1e9 / self.fps)
        return frame

    def stop(self) -> None:
        """停止假相机（幂等）。"""
        with self._lock:
            self._started = False


# ---------------------------------------------------------------------------
# 假机械臂：与 CONTRACT 第 2 节签名一致（只读，绝不下发指令）
# ---------------------------------------------------------------------------
class FakeArm:
    """假机械臂：后台线程按 poll_hz 生成样本，可模拟静止/运动交替。

    mode: "steady" 全静止 / "moving" 全运动 / "alternating" 静止与运动交替。
    """

    def __init__(self, can: str = "can0", poll_hz: float = 200.0,
                 mode: str = "alternating", steady_period_s: float = 1.5,
                 motion_period_s: float = 0.6, seed: int = 7) -> None:
        self.can = can
        self.poll_hz = float(poll_hz)
        self.mode = mode
        self.steady_period_s = float(steady_period_s)
        self.motion_period_s = float(motion_period_s)
        self._rng = np.random.default_rng(seed)
        self._thread: threading.Thread | None = None
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._samples: list["RobotState"] = []
        self._start_time = 0.0
        self._error: Exception | None = None

    # -- 生命周期 ---------------------------------------------------------
    def start(self) -> None:
        """连接（假）并启动后台只读采样线程。"""
        if self._thread is not None:
            return
        self._start_time = time.monotonic()
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._loop, name="FakeArmPoller", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """停止采样线程（幂等）。"""
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    # -- 采样线程 ---------------------------------------------------------
    def _is_motion_phase(self, elapsed: float) -> bool:
        if self.mode == "steady":
            return False
        if self.mode == "moving":
            return True
        cycle = self.steady_period_s + self.motion_period_s
        return (elapsed % cycle) >= self.steady_period_s

    def _hold_pose(self, hold_index: int) -> tuple[list[float], list[float]]:
        """第 hold_index 个“示教 hold”的关节角/末端位姿（各 hold 不同，模拟人工拖拽）。"""
        angle = hold_index * 0.9
        joints = [3.4 + 4.0 * math.sin(angle),
                  -0.6 + 6.0 * math.cos(angle * 1.3 + 0.3),
                  1.2 + 4.0 * math.sin(angle * 0.7),
                  34.4 + 8.0 * math.cos(angle * 1.1),
                  -7.3 + 7.0 * math.sin(angle * 1.7),
                  7.5 + 10.0 * math.cos(angle * 2.1)]
        pose = [312.5 + 40.0 * math.sin(angle),
                15.2 + 30.0 * math.cos(angle * 1.4),
                188.4 + 20.0 * math.sin(angle * 2.0 + 0.5),
                179.8 + 12.0 * math.sin(angle * 1.7),
                0.4 + 10.0 * math.cos(angle),
                -37.2 + 15.0 * math.sin(angle * 1.2)]
        return joints, pose

    def _make_state(self) -> "RobotState":
        now = time.monotonic_ns()
        elapsed = time.monotonic() - self._start_time
        moving = self._is_motion_phase(elapsed)
        if self.mode == "alternating":
            hold_index = int(elapsed / (self.steady_period_s + self.motion_period_s))
        else:
            hold_index = 0
        joints, pose = self._hold_pose(hold_index)
        if moving:
            # 运动段：在下一 hold 位姿附近大幅摆动，使静止性判定稳定判为“运动”
            next_joints, next_pose = self._hold_pose(hold_index + 1)
            cycle = self.steady_period_s + self.motion_period_s
            ratio = max(0.0, min(1.0, (elapsed % cycle - self.steady_period_s)
                                  / max(self.motion_period_s, 1e-6)))
            joints = [a * (1 - ratio) + b * ratio for a, b in zip(joints, next_joints)]
            pose = [a * (1 - ratio) + b * ratio for a, b in zip(pose, next_pose)]
            wave = math.sin(elapsed * 25.0)
            joints = [v + 3.0 * wave for v in joints]
            pose = [v + 4.0 * wave for v in pose]
        jitter = self._rng.normal(0.0, 0.01, size=6)
        joints = [float(v + j) for v, j in zip(joints, jitter)]
        pose = [float(v + n) for v, n in zip(pose, self._rng.normal(0.0, 0.01, 6))]
        return make_robot_state(now, joints, pose, gripper_mm=0.0)

    def _loop(self) -> None:
        period = 1.0 / self.poll_hz
        try:
            while not self._stop_evt.is_set():
                state = self._make_state()
                with self._lock:
                    self._samples.append(state)
                    if len(self._samples) > 20000:
                        del self._samples[:10000]
                self._stop_evt.wait(period)
        except Exception as exc:  # noqa: BLE001 - 与真实驱动一致：线程异常要暴露
            self._error = exc

    # -- 查询 API ---------------------------------------------------------
    def state(self) -> "RobotState | None":
        """最近一次样本。"""
        if self._error is not None:
            raise RuntimeError(f"FakeArm 采样线程异常: {self._error}")
        with self._lock:
            return self._samples[-1] if self._samples else None

    def latest(self) -> "RobotState | None":
        """同 state()。"""
        return self.state()

    def samples_since(self, host_ns: int) -> list["RobotState"]:
        """返回 host_ns 之后的样本（升序）。"""
        with self._lock:
            return [s for s in self._samples if s.host_ns > host_ns]

    def is_steady(self, window_s: float = 0.3, joint_tol_deg: float = 0.15,
                  pose_tol_mm: float = 0.5, pose_tol_deg: float = 0.2) -> bool:
        """基于最近窗口内样本抖动判断是否静止。"""
        with self._lock:
            samples = self._samples[-max(2, int(window_s * self.poll_hz)):]
        if len(samples) < 2:
            return False
        joints = np.array([s.joints_deg for s in samples], dtype=np.float64)
        if float(np.max(np.ptp(joints, axis=0))) > joint_tol_deg:
            return False
        pos = np.array([[s.x_mm, s.y_mm, s.z_mm] for s in samples], dtype=np.float64)
        if float(np.max(np.ptp(pos, axis=0))) > pose_tol_mm:
            return False
        rpy = np.array([[s.rx_deg, s.ry_deg, s.rz_deg] for s in samples], dtype=np.float64)
        if float(np.max(np.ptp(rpy, axis=0))) > pose_tol_deg:
            return False
        return True

    def fps_estimate(self) -> float:
        """按最近 100 个样本估算采样频率。"""
        with self._lock:
            samples = self._samples[-100:]
        if len(samples) < 2:
            return 0.0
        span_ns = samples[-1].host_ns - samples[0].host_ns
        return float((len(samples) - 1) * 1e9 / span_ns) if span_ns > 0 else 0.0


def board_center_local() -> np.ndarray:
    """棋盘板面中心在板坐标系下的坐标（米）。"""
    return np.array([(BOARD_COLS + 1) * SQUARE_M / 2.0, (BOARD_ROWS + 1) * SQUARE_M / 2.0, 0.0])


def pose_from_center(rvec_deg: Sequence[float], center_m: Sequence[float]) -> np.ndarray:
    """由“棋盘中心在相机系下的位置”反解 render_chessboard 需要的 tvec。"""
    rot_mat, _ = _rodrigues_rvec(np.radians(np.asarray(rvec_deg, dtype=np.float64)))
    center = np.asarray(center_m, dtype=np.float64).reshape(3)
    return center - rot_mat @ board_center_local()


def project_board_corners(intrinsics: "CameraIntrinsics", rvec_deg: Sequence[float],
                          tvec_m: Sequence[float]) -> np.ndarray:
    """投影棋盘 4 个外框角点到像素坐标（4x2），用于检查是否完整落在画面内。"""
    rot_mat, _ = _rodrigues_rvec(np.radians(np.asarray(rvec_deg, dtype=np.float64)))
    tvec = np.asarray(tvec_m, dtype=np.float64).reshape(3)
    board_w_m = (BOARD_COLS + 1) * SQUARE_M
    board_h_m = (BOARD_ROWS + 1) * SQUARE_M
    corners = np.array([
        [0.0, 0.0, 0.0], [board_w_m, 0.0, 0.0],
        [board_w_m, board_h_m, 0.0], [0.0, board_h_m, 0.0],
    ])
    cam_pts = (rot_mat @ corners.T).T + tvec
    fx, fy, cx, cy = intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy
    return np.stack([
        fx * cam_pts[:, 0] / cam_pts[:, 2] + cx,
        fy * cam_pts[:, 1] / cam_pts[:, 2] + cy,
    ], axis=1)
