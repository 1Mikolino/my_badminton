# -*- coding: utf-8 -*-
"""机械臂控制（2 转 + 1 伸缩）：末端点到点 → IK → 下发关节目标。

本模块是**纯算法**：只做逆运动学 + 目标管理，不接触 MuJoCo。
"关节目标怎么变成力矩/指令"由硬件后端负责：

    SimBackend  ：参考轨迹斜坡 + PD + 重力补偿 + 自适应增益 → data.ctrl
    RealBackend ：换算成 pymycobot 的 send_angles(angles, speed)

关节顺序统一 [yaw, pitch, ext]：
    yaw   rad，绕 z，0 时连杆指向 +x
    pitch rad，绕 y，**正 = 向下**
    ext   m，伸缩量；实际伸展长度 = base_length + ext
"""

import sys
from pathlib import Path

import numpy as np

# 让 `hal`（在 src/hal）可导入
_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import arm_kinematics as K
import constants as C


def _wrap(a):
    """角度差折算到 [-π, π]。"""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class ArmController:
    """单个机器人的机械臂控制器。

    用法（每个控制周期）：
        arm.move_to_point(target_world)   # 或用 move_to_joint(yaw, pitch, ext)
        arm.step()                        # 下发关节目标
        hal.step()                        # 推进世界
    """

    def __init__(self, hal, side, arm_cfg,
                 home_yaw=0.0, home_pitch=0.0, home_ext=0.0):
        if side not in ("left", "right"):
            raise ValueError(f"side 必须是 left/right，收到 {side}")

        self.hal = hal
        self.side = side
        self.dt = float(hal.dt)

        self.base = float(arm_cfg["base_length"])
        self.link_max = float(arm_cfg["link_length"])
        self.stroke = self.link_max - self.base
        self.w_max = float(arm_cfg["max_angular_speed"])
        self.v_max_lin = float(arm_cfg["max_linear_speed"])
        self.v_lim = np.array([self.w_max, self.w_max, self.v_max_lin])

        self.home = np.array([home_yaw, home_pitch, home_ext], dtype=float)
        self.q_target = self.home.copy()

    # ------------------------------------------------------------------
    # 状态读取（全部走 HAL）
    # ------------------------------------------------------------------
    @property
    def chassis_xy(self):
        """底盘当前水平位置（肩关节就在这个 x,y 上）。"""
        return np.asarray(self.hal.read_chassis(self.side).pos, dtype=float).copy()

    @property
    def shoulder(self):
        return K.shoulder_world(self.chassis_xy)

    @property
    def joint_angles(self):
        """【实际】关节状态 [yaw, pitch, ext]。"""
        return np.asarray(self.hal.read_arm(self.side).angles, dtype=float).copy()

    @property
    def joint_velocity(self):
        """【实际】关节速度 [ω_yaw, ω_pitch, v_ext]。"""
        return np.asarray(self.hal.read_arm(self.side).velocities, dtype=float).copy()

    @property
    def joint_speed(self):
        return np.abs(self.joint_velocity)

    @property
    def reach(self):
        """【实际】当前伸展长度 = base + ext。"""
        return self.base + float(self.joint_angles[2])

    @property
    def racket_world(self):
        """【实际】球拍中心的世界坐标。"""
        return np.asarray(self.hal.read_arm(self.side).racket_pos, dtype=float).copy()

    def fk_racket_world(self):
        """用正解算球拍位置（应与 racket_world 一致）。"""
        yaw, pitch, ext = self.joint_angles
        return K.racket_world(self.chassis_xy, yaw, pitch,
                              K.total_length(self.base, ext))

    # ------------------------------------------------------------------
    # 目标设定
    # ------------------------------------------------------------------
    def move_to_joint(self, yaw, pitch, ext):
        """直接给三个关节（yaw/pitch 弧度，ext 米）。"""
        self.q_target = np.array([yaw, pitch, ext], dtype=float)
        return True

    def move_to_point(self, target_world, chassis_xy=None):
        """给世界坐标的末端目标 → IK → 关节目标。不可达返回 False。"""
        cx = self.chassis_xy if chassis_xy is None else np.asarray(chassis_xy, float)
        rel = np.asarray(target_world, dtype=float) - K.shoulder_world(cx)
        sol = K.ik(rel, self.link_max, self.base)
        if sol is None:
            return False
        self.q_target = np.array(sol, dtype=float)
        return True

    def can_reach(self, target_world, chassis_xy=None):
        """球拍能不能够到这个世界坐标点（不改变目标）。"""
        cx = self.chassis_xy if chassis_xy is None else np.asarray(chassis_xy, float)
        rel = np.asarray(target_world, dtype=float) - K.shoulder_world(cx)
        return K.ik(rel, self.link_max, self.base) is not None

    # ------------------------------------------------------------------
    # 控制
    # ------------------------------------------------------------------
    def step(self):
        """把当前关节目标下发给硬件后端。

        限速、PD、重力补偿都在后端实现 —— 这里只负责"我要去哪"。
        """
        self.hal.command_arm_joints(self.side, self.q_target, self.v_lim)
        return self.q_target

    def at_target(self, tol_yaw=np.radians(0.5), tol_ext=0.003):
        """【实际】关节是否已到位（yaw 按最短路径比较）。"""
        err = self.q_target - self.joint_angles
        err[0] = _wrap(err[0])
        tol = np.array([tol_yaw, tol_yaw, tol_ext])
        return bool(np.all(np.abs(err) < tol))

    def reset(self):
        """回到初始（home）目标（物理复位由 hal.reset() 负责）。"""
        self.q_target = self.home.copy()
