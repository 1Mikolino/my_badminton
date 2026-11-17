# -*- coding: utf-8 -*-
"""MuJoCo 仿真后端：`RobotHAL` 的仿真实现。

原本散在 chassis_control / arm_control 里的"怎么把这个指令变成关节力矩"
这一层逻辑，全部收拢到这里 —— 因为那是**仿真实现细节**，
真机后端会用完全不同的方式实现（比如 pymycobot 的 send_angles）。

机械臂跟踪用的控制律（只在仿真后端里）：
    ① 参考轨迹斜坡：q_ref 每步最多走 v_max·dt      → 天然限速
    ② PD：tau = kp·(q_ref − q) − kd·q̇
    ③ 加 qfrc_bias 做重力/科氏补偿               → 否则会被重力拽下去
    ④ kp/kd 按 MuJoCo 实时质量矩阵自适应          → 换了臂长/构型也不用重调
"""

import numpy as np
import mujoco

import constants as C
import scene_setup as S
from hal.base import ArmState, ChassisState, RobotHAL


def _wrap(a):
    """把角度差折算到 [-π, π]（yaw 关节会绕圈）。"""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class _ArmTrack:
    """单条机械臂的仿真跟踪状态。"""

    def __init__(self, model, side, arm_cfg, home):
        self.side = side
        self.p = side[0]
        self.base = float(arm_cfg["base_length"])
        self.link_max = float(arm_cfg["link_length"])
        self.wn = 25.0
        self.zeta = 1.0
        self.tau_max = np.array([100.0, 100.0, 300.0])

        names = ("j1", "j2", "j3")
        self.jnt = [S.jid(model, f"{self.p}_{n}") for n in names]
        self.qadr = [int(model.jnt_qposadr[j]) for j in self.jnt]
        self.dof = [int(model.jnt_dofadr[j]) for j in self.jnt]
        self.act = [S.aid(model, f"{self.p}_{n}_tau") for n in names]
        self.w_max = float(arm_cfg["max_angular_speed"])
        self.v_max_lin = float(arm_cfg["max_linear_speed"])
        self.v_lim = np.array([self.w_max, self.w_max, self.v_max_lin])
        # 参考轨迹的加速度上限（0 → 满速用 ramp_time 秒）
        self.ramp_time = 0.08
        self.a_lim = self.v_lim / self.ramp_time

        self.home = np.asarray(home, dtype=float)
        self.q_target = self.home.copy()
        self.q_ref = self.home.copy()
        self.v_ref = np.zeros(3)
        self.M = np.eye(3)
        # 参考轨迹与实际位置"脱节"多少算被瞬移过（正常跟踪滞后要小于此值）
        self.sync_tol = np.array([0.50, 0.50, 0.15])


class SimBackend(RobotHAL):
    """MuJoCo 实现。"""

    def __init__(self, phys, arm_cfg, model=None, data=None,
                 ball_pos=None, ball_vel=(0.0, 0.0, 0.0)):
        self.phys = phys
        self.arm_cfg = arm_cfg
        self.model = S.load_match_model() if model is None else model
        self.data = mujoco.MjData(self.model) if data is None else data

        self._dt = float(self.model.opt.timestep)
        self.arms = {
            side: _ArmTrack(self.model, side, arm_cfg,
                            home=(np.radians(C.ROBOT_HOME_YAW[side]), 0.0, 0.0))
            for side in self.SIDES
        }
        self._chassis = {}
        for side in self.SIDES:
            p = side[0]
            self._chassis[side] = {
                "body": S.bid(self.model, f"robot_{side}"),
                "dof": [int(self.model.jnt_dofadr[S.jid(self.model, f"{p}_cx")]),
                        int(self.model.jnt_dofadr[S.jid(self.model, f"{p}_cy")])],
                "act": [S.aid(self.model, f"{p}_cx_vel"),
                        S.aid(self.model, f"{p}_cy_vel")],
            }
        self._gain_tick = 0

        self.reset(ball_pos=ball_pos, ball_vel=ball_vel)

    # ==================================================================
    # 世界
    # ==================================================================
    @property
    def dt(self):
        return self._dt

    def step(self):
        # 构型一变质量矩阵就变（伸缩关节从 0 伸到 0.75 m 时俯仰惯量差一个数量级），
        # 所以必须**在算力矩之前**刷新：用旧矩阵算出的力矩会让轻构型被过驱动
        # （实测 reset 瞬移后第一步俯仰就冲到 21 rad/s）。
        self._refresh_gains()
        self._track_arms()
        S.apply_ball_drag(self.data, self.model, self.phys)
        mujoco.mj_step(self.model, self.data)

    # ==================================================================
    # 感知
    # ==================================================================
    def ball_state(self):
        return S.ball_state(self.data, self.model)

    def set_ball_state(self, pos, vel):
        S.set_ball(self.data, self.model, pos, vel)
        mujoco.mj_forward(self.model, self.data)

    # ==================================================================
    # 底盘
    # ==================================================================
    def read_chassis(self, side):
        c = self._chassis[side]
        return ChassisState(
            pos=np.asarray(self.data.xpos[c["body"]][:2], dtype=float).copy(),
            vel=np.array([self.data.qvel[c["dof"][0]],
                          self.data.qvel[c["dof"][1]]], dtype=float),
        )

    def command_chassis_velocity(self, side, v_xy):
        c = self._chassis[side]
        v = np.asarray(v_xy, dtype=float)
        self.data.ctrl[c["act"][0]] = float(v[0])
        self.data.ctrl[c["act"][1]] = float(v[1])

    # ==================================================================
    # 机械臂
    # ==================================================================
    def read_arm(self, side):
        st = self.arms[side]
        return ArmState(
            angles=np.array([self.data.qpos[a] for a in st.qadr], dtype=float),
            velocities=np.array([self.data.qvel[d] for d in st.dof], dtype=float),
            racket_pos=np.asarray(
                self.data.xpos[S.bid(self.model, f"{st.p}_racket")],
                dtype=float).copy(),
        )

    def command_arm_joints(self, side, q_target, v_max=None):
        st = self.arms[side]
        st.q_target = np.asarray(q_target, dtype=float).copy()
        if v_max is not None:
            st.v_lim = np.asarray(v_max, dtype=float).copy()

    def command_racket_pose(self, side, pos, max_speed=None):
        """笛卡尔目标 → IK → 关节指令。目标不可达时明确报错。"""
        import arm_kinematics as K

        st = self.arms[side]
        cx = np.asarray(self.data.xpos[self._chassis[side]["body"]][:2], dtype=float)
        rel = np.asarray(pos, dtype=float) - K.shoulder_world(cx)
        sol = K.ik(rel, st.link_max, st.base)
        if sol is None:
            raise ValueError(
                f"command_racket_pose: 目标 "
                f"{np.round(np.asarray(pos, float), 3).tolist()} 超出可达范围"
                f"（肩关节 {np.round(K.shoulder_world(cx), 3).tolist()}，"
                f"伸展 {st.base}~{st.link_max} m）")
        self.command_arm_joints(side, sol, max_speed)
        return sol

    # ==================================================================
    # 复位
    # ==================================================================
    def reset(self, ball_pos=None, ball_vel=(0.0, 0.0, 0.0)):
        kw = {}
        if ball_pos is not None:
            kw["ball_pos"] = ball_pos
            kw["ball_vel"] = ball_vel
        S.reset_scene(self.model, self.data, **kw)
        for side, st in self.arms.items():
            st.q_target = st.home.copy()
            st.q_ref = st.home.copy()
            st.v_ref = np.zeros(3)
        self._refresh_gains()

    # ==================================================================
    # 内部：机械臂跟踪
    # ==================================================================
    def _refresh_gains(self):
        """取 MuJoCo 实时质量矩阵的 3×3 子块，供计算力矩控制使用。

        为什么不用"对角 PD"（tau = Iᵢ·ω²·eᵢ）：这条臂的伸缩关节让质量矩阵
        出现很强的非对角耦合（J2 转动时 J3 的滑杆位置会改变转动惯量），
        只按对角项设增益会在构型变化时失稳——实测俯仰关节出现 ±35 rad/s
        的逐周期震荡。用完整子块 M⁻¹ 后闭环解耦，本质上是 q̈ = a_des。
        """
        M = np.zeros((self.model.nv, self.model.nv))
        mujoco.mj_fullM(self.model, self.data, M)
        for st in self.arms.values():
            st.M = M[np.ix_(st.dof, st.dof)].copy()

    def _track_arms(self):
        for st in self.arms.values():
            q = np.array([self.data.qpos[a] for a in st.qadr], dtype=float)
            qd = np.array([self.data.qvel[d] for d in st.dof], dtype=float)
            bias = np.array([self.data.qfrc_bias[d] for d in st.dof], dtype=float)

            # ⓪ 复位检测：外部直接改 qpos（reset_scene / 换场景 = 瞬移），
            #    参考轨迹必须跟着跳到实际位置，否则控制器会对着巨大的位置误差猛推。
            #    ⚠ 判据要区分"正常跟踪滞后"（参考始终在前方，与 v_ref 同向）
            #      和"被瞬移"（实际位置跑到参考的另一侧）。只看距离会把高速
            #      跟踪时的正常滞后（实测可达 0.38 rad）误判成瞬移，反复重置
            #      参考轨迹 → 关节逐周期震荡 ±35 rad/s。
            jump = st.q_ref - q
            jump[0] = _wrap(jump[0])
            moving = np.abs(st.v_ref) > 1e-9
            stale = (np.abs(jump) > st.sync_tol) & (
                ~moving | (np.sign(jump) != np.sign(st.v_ref)))
            st.q_ref = np.where(stale, q, st.q_ref)
            st.v_ref = np.where(stale, 0.0, st.v_ref)

            # ① 参考轨迹：速度限幅 + 加速度限幅（梯形速度曲线，不会突然满速起步）
            rem = st.q_target - st.q_ref
            rem[0] = _wrap(rem[0])
            v_des = np.clip(rem / self._dt, -st.v_lim, st.v_lim)
            st.v_ref = st.v_ref + np.clip(
                v_des - st.v_ref, -st.a_lim * self._dt, st.a_lim * self._dt)

            step = st.v_ref * self._dt
            landed = np.abs(step) >= np.abs(rem)
            st.q_ref = st.q_ref + np.where(landed, rem, step)
            st.v_ref = np.where(landed, 0.0, st.v_ref)

            # ② 计算力矩控制：期望加速度 → 力矩（闭环精确解耦，不受耦合惯量影响）
            #    期望加速度 = 位置项 + 速度前馈/阻尼项
            #    ⚠ 必须给期望加速度限幅：位置误差项是 ωn²·e，增益很硬，
            #      不限幅时会算出几十倍于硬件能力的加速度，力矩被 tau_max 削平后
            #      变成 bang-bang 极限环（实测俯仰关节 ±35 rad/s 逐周期震荡）。
            #      限幅后回路始终在线性区，杆子按 v_lim/ramp_time 平滑加减速。
            err = st.q_ref - q
            err[0] = _wrap(err[0])
            a_des = st.wn ** 2 * err + 2.0 * st.zeta * st.wn * (st.v_ref - qd)
            a_des = np.clip(a_des, -st.a_lim, st.a_lim)
            # 速度硬限：一步之内不允许把 |qd| 推过 v_lim（真机驱动器同样有速度环）
            a_des = np.clip(a_des,
                            (-st.v_lim - qd) / self._dt,
                            (st.v_lim - qd) / self._dt)
            tau = st.M @ a_des + bias

            # ③ 力矩限幅
            tau = np.clip(tau, -st.tau_max, st.tau_max)
            for i, a in enumerate(st.act):
                self.data.ctrl[a] = float(tau[i])
