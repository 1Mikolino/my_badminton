# -*- coding: utf-8 -*-
"""底盘运动控制：把「去 (x, y)」变成受硬件约束的速度指令。

本模块是**纯算法**：只依赖 `hal.RobotHAL` 接口，不接触 MuJoCo。
真正的"速度指令怎么变成轮子转速"由硬件后端负责（仿真 / 真机）。

硬件约束全部来自 config/chassis.yaml 的 profile（sponge 全向轮档）：
    max_vx / max_vy   各轴最大速度        m/s
    max_accel         最大加速度（矢量模） m/s^2
    x_range / y_range 相对 home 的可达范围 m

控制思路（三件事叠加，按顺序）：
    ① 比例控制   v_des = kp · 位置误差        —— 远了跑快、近了跑慢
    ② 制动约束   v_des = clip(±√(2·a·剩余距离)) —— 保证刹得住，不冲过头
    ③ 加速度限幅 v_cmd 每步变化 ≤ a·margin·dt —— 模拟电机加速能力
"""

import sys
from pathlib import Path

import numpy as np

# 让 `hal`（在 src/hal）可导入
_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import constants as C


class ChassisController:
    """单个机器人的底盘控制器。

    用法（每个控制周期）：
        ctrl.move_to((x, y))      # 设定目标
        ctrl.step()               # 下发速度指令
        hal.step()                # 推进世界
    """

    def __init__(self, hal, side, profile, kp=3.0, arrive_tol=0.005,
                 accel_margin=0.75):
        if side not in ("left", "right"):
            raise ValueError(f"side 必须是 left/right，收到 {side}")

        self.hal = hal
        self.side = side
        self.prof = profile
        self.kp = kp
        self.arrive_tol = arrive_tol
        self.accel_margin = float(accel_margin)
        self.dt = float(hal.dt)

        self.home = np.asarray(C.ROBOT_HOME[side], dtype=float)

        # 可达范围（相对 home）
        self.lim_lo = np.array([profile["x_range"][0], profile["y_range"][0]], float)
        self.lim_hi = np.array([profile["x_range"][1], profile["y_range"][1]], float)

        self.v_cmd = np.zeros(2)
        self.target = self.home.copy()

    # ------------------------------------------------------------------
    # 状态读取
    # ------------------------------------------------------------------
    @property
    def position(self):
        """底盘中心的世界坐标 (x, y)。"""
        return np.asarray(self.hal.read_chassis(self.side).pos, dtype=float).copy()

    @property
    def qpos_xy(self):
        """底盘相对 home 的位移。"""
        return self.position - self.home

    @property
    def velocity(self):
        """底盘的世界速度 (vx, vy)。"""
        return np.asarray(self.hal.read_chassis(self.side).vel, dtype=float).copy()

    @property
    def speed(self):
        return float(np.linalg.norm(self.velocity))

    # ------------------------------------------------------------------
    # 目标设定
    # ------------------------------------------------------------------
    def can_reach(self, target_xy):
        """目标是否在底盘可达范围内。"""
        d = np.asarray(target_xy, dtype=float) - self.home
        return bool(np.all(d >= self.lim_lo - 1e-9) and np.all(d <= self.lim_hi + 1e-9))

    def move_to(self, target_xy):
        """设定目标位置（超出范围不会夹紧，到边界就停）。"""
        self.target = np.asarray(target_xy, dtype=float)
        return self

    def at_target(self, tol=None):
        tol = self.arrive_tol if tol is None else tol
        return bool(np.linalg.norm(self.target - self.position) < tol)

    # ------------------------------------------------------------------
    # 控制
    # ------------------------------------------------------------------
    def step(self):
        """算一个控制周期的速度指令并下发给硬件后端。

        ⚠️ 判定"该不该刹车"和 at_target() 必须用同一个判据（总距离），
           否则对角线方向会出现"控制器觉得该停了、at_target 觉得还没到"的死锁。
        """
        err = self.target - self.position
        dist = float(np.linalg.norm(err))

        v_lim = np.array([self.prof["max_vx"], self.prof["max_vy"]], float)
        a_max = float(self.prof["max_accel"])

        if dist < self.arrive_tol:
            v_des = np.zeros(2)
        else:
            direction = err / dist
            v_mag = self.kp * dist                                   # ① 比例
            v_brake = np.sqrt(2.0 * a_max * max(dist - self.arrive_tol, 0.0))
            v_mag = min(v_mag, v_brake)                              # ② 制动约束
            v_des = direction * v_mag
            v_des = np.clip(v_des, -v_lim, v_lim)                    # 各轴限速

        # ③ 加速度限幅（留 accel_margin 余量给执行器跟踪超调）
        dv = v_des - self.v_cmd
        dvn = float(np.linalg.norm(dv))
        max_dv = a_max * self.accel_margin * self.dt
        if dvn > max_dv > 0.0:
            dv *= max_dv / dvn
        v_cmd = self.v_cmd + dv
        v_cmd = np.clip(v_cmd, -v_lim, v_lim)

        # 位置范围保护：贴近边界时不再往外走
        q = self.qpos_xy
        for i in range(2):
            if q[i] <= self.lim_lo[i] + 1e-3 and v_cmd[i] < 0.0:
                v_cmd[i] = 0.0
            if q[i] >= self.lim_hi[i] - 1e-3 and v_cmd[i] > 0.0:
                v_cmd[i] = 0.0

        self.v_cmd = v_cmd
        self.hal.command_chassis_velocity(self.side, v_cmd)
        return self.position

    def brake(self):
        """立刻给 0 速度指令。"""
        self.target = self.position
        return self.step()

    def reset(self):
        """只清控制器内部状态（物理位置由 hal.reset() 负责）。"""
        self.v_cmd = np.zeros(2)
        self.target = self.home.copy()
