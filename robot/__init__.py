#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""机械臂安全运动控制层（左臂 can0，PiPER X）。

对外接口::

    from robot import PiperCommander, ArmState, SafetyLimits, MotionSafetyError

    with PiperCommander(can="can0") as arm:   # 只连接，不使能
        arm.enable()
        arm.hold()                            # 零位移保持（自动切 CAN 模式）
        arm.move_pose(x_mm, y_mm, z_mm, rx_deg, ry_deg, rz_deg, speed_percent=10)
        arm.open_gripper()

单位：位置 mm、姿态/关节 deg、速度 %、夹爪 mm、时间 s。
"""
from robot.control import PiperCommander
from robot.recover import recover_joint_limits
from robot.stream import ArmState
from robot.ik import Pose, pose_delta
from robot.safety import (
    MotionSafetyError,
    MotionTimeout,
    SafetyLimits,
    state_pose,
)

__all__ = [
    "ArmState",
    "PiperCommander",
    "recover_joint_limits",
    "Pose",
    "pose_delta",
    "state_pose",
    "SafetyLimits",
    "MotionSafetyError",
    "MotionTimeout",
]
