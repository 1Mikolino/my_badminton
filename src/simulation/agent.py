# -*- coding: utf-8 -*-
"""单球智能体：把感知/估计/预测/规划/执行串成一个闭环。

状态机（对标指南 §4.5 的 IDLE→TRACK→ALIGN→STRIKE→RECOVER→LET_GO）：

    IDLE     没有来球，回 home 待命
    TRACK    球在飞，底盘跑向拦截位置
    ALIGN    快到了，机械臂把球拍举到拦截点
    STRIKE   球拍守在拦截点，等球进入击球窗口 → 判定命中 → 回球
    RECOVER  打完回 home
    LET_GO   球够不到，放弃（不追）

一个控制周期的顺序：
    ① 感知（带噪声/延迟/漏检） → ② Kalman 估计
    ③ 周期性重规划（physics.rollout + InterceptPlanner）
    ④ 状态机决定底盘/机械臂目标
    ⑤ 下发控制

性能说明：
    physics.rollout 一次约 40 ms，所以规划不能每帧都做（控制周期只有 8 ms）。
    这里每 replan_every 帧（默认 12 帧 ≈ 0.1 s）重算一次。
    真机部署时应该把 rollout 向量化（M2 思考题 7）。
"""

import numpy as np

import constants as C
import physics
import scene_setup as S
from arm_control import ArmController
from chassis_control import ChassisController
from estimator import KalmanBallEstimator
from hit_plan import InterceptPlanner
from perception import PerceptionPipeline
from return_shot import (mirror_zones, pick_target_zone,
                         solve_return_velocity, strike_ball)


class SingleBallAgent:
    """控制一个机器人打一个来球的完整智能体。"""

    def __init__(self, hal, side, phys, pcfg, prof, arm_cfg, zones_cfg,
                 hit_radius=0.20, strike_dist=0.40, replan_every=12, rng=None):
        self.hal = hal
        self.side = side
        self.phys = phys
        self.dt = float(hal.dt)
        self.hit_radius = float(hit_radius)
        self.strike_dist = float(strike_dist)
        self.replan_every = int(replan_every)
        self.rng = np.random.default_rng(0) if rng is None else rng
        # 右机器人的目标区要镜像到 x>0 那一半场
        self.zones_cfg = mirror_zones(zones_cfg) if side == "right" else zones_cfg

        # ---- 感知 / 估计 / 规划 ----
        self.pipe = PerceptionPipeline(pcfg)
        self.est = KalmanBallEstimator(pcfg, phys)
        # 舒服击球高度带：跟着肩高走。
        # 写死成固定值（比如 0.45~1.10）会出问题：肩高一旦抬高，
        # 规划器仍然偏好"等球落到很低再接"，白白浪费反应时间。
        band = (C.SHOULDER_HEIGHT - 0.45, C.SHOULDER_HEIGHT + 0.55)
        self.planner = InterceptPlanner(
            prof, C.ROBOT_HOME[side], reach=arm_cfg["link_length"],
            shoulder_z=C.SHOULDER_HEIGHT,
            traj_dt=phys["rollout_dt"], height_band=band)

        # ---- 执行（走 HAL，不接触 MuJoCo）----
        self.chassis = ChassisController(hal, side, prof)
        self.arm = ArmController(hal, side, arm_cfg,
                                 home_yaw=np.radians(C.ROBOT_HOME_YAW[side]))

        self.reset()

    # ------------------------------------------------------------------
    def reset(self):
        """新的一球：清空状态、回 home。"""
        self.chassis.reset()
        self.arm.reset()
        self.chassis.move_to(self.chassis.home)
        self.arm.move_to_joint(*self.arm.home)
        self.rearm()

    def rearm(self):
        """只清【决策状态 + 感知/估计】，不动位置。

        回合中换球用：刚打完的机器人要立刻准备好接下一拍，
        但不能把底盘/手臂瞬移回家。
        """
        self.pipe.reset()
        self.est.reset()
        self.plan = None
        self.chassis_target = None
        self.t_hit_abs = None
        self.hit_done = False
        self.hit_info = None
        self.state = "IDLE"
        self.frame = 0
        self.t = 0.0
        self.obs_count = 0
        self.miss_count = 0

    # ------------------------------------------------------------------
    def _replan(self, t):
        """用最新估计外推轨迹，重新规划拦截点。"""
        ep, ev = self.est.position, self.est.velocity
        traj = physics.rollout(ep, ev, self.phys)
        plan = self.planner.plan(traj, from_xy=self.chassis.position)
        if plan is None:
            # ⚠️ 不要清掉已有计划：球越飞越低，末段往往已经"无可行点"，
            #    但之前承诺的那个拦截点仍然有效。清掉会导致状态机
            #    在球快要到拍的瞬间退回 LET_GO，从而永远打不到。
            return
        self.plan = plan
        self.t_hit_abs = t + plan.t_hit
        # 底盘目标只认第一次规划（避免来回抖动）
        if self.chassis_target is None:
            self.chassis_target = plan.chassis_target.copy()
            self.chassis.move_to(self.chassis_target)

    # ------------------------------------------------------------------
    def step(self, true_pos, t, active=True):
        """走一个控制周期。返回事件 dict（命中时 hit=True）。

        active=False 时只保持 home 姿态，不做感知/规划/击球——
        发球方在自己刚发出去的球还没过网时用这个，免得去够自己的发球。
        """
        self.t = t
        self.frame += 1

        if not active:
            self.state = "RECOVER"
            self.chassis.move_to(self.chassis.home)
            self.arm.move_to_joint(*self.arm.home)
            self.chassis.step()
            self.arm.step()
            return {"hit": False}

        event = {"hit": False}

        # ---------- ① 感知 ----------
        z = self.pipe.step(true_pos)
        if z is None:
            self.miss_count += 1
        else:
            self.obs_count += 1

        # ---------- ② 估计 ----------
        self.est.step(z, self.dt)

        # ---------- ③ 周期性重规划 ----------
        if self.est.initialized and not self.hit_done \
                and self.frame % self.replan_every == 0:
            self._replan(t)

        # ---------- ④ 状态机 ----------
        # ⚠️ 状态转移用【实际的球拍-球距离】驱动，而不是"距离命中的时间"。
        #    因为规划每 replan_every 帧刷新一次，倒计时会被反复重置，
        #    用它做判据会导致状态机永远停在 TRACK。
        gap = float(np.linalg.norm(self.arm.racket_world - true_pos))

        if self.hit_done:
            self.state = "RECOVER"

        elif self.plan is None:
            # 没有可行拦截点：还没看到球 → IDLE；看到了但够不到 → LET_GO
            self.state = "IDLE" if not self.est.initialized else "LET_GO"

        else:
            # 机械臂瞄准拦截点。用【实际底盘位置】解 IK：
            # 底盘未必精确到位（允许 12 cm），用计划位置解会把这点误差
            # 原封不动加到球拍上；用实际位置解则球拍能补偿底盘误差。
            self.arm.move_to_point(self.plan.pos)

            if gap < self.strike_dist:
                self.state = "STRIKE"          # 球已经到拍子附近
            elif self.chassis.at_target(tol=0.12):
                self.state = "ALIGN"           # 底盘到位，举着拍等球
            else:
                self.state = "TRACK"           # 还在跑位

        # ---------- ⑤ 命中判定 ----------
        if self.state == "STRIKE" and not self.hit_done and gap < self.hit_radius:
            event = self._on_hit(true_pos, t)
            self.hit_done = True
            self.state = "RECOVER"

        # ---------- ⑥ 下发控制 ----------
        if self.state == "RECOVER":
            self.chassis.move_to(self.chassis.home)
            self.arm.move_to_joint(*self.arm.home)

        self.chassis.step()
        self.arm.step()
        return event

    # ------------------------------------------------------------------
    def _on_hit(self, hit_pos, t):
        """判定命中：解出回球速度并把球打出去。"""
        zone_name, target_xy = pick_target_zone(self.zones_cfg, self.rng)
        sol = solve_return_velocity(hit_pos, target_xy, self.phys)
        if sol is None:
            return {"hit": True, "return_ok": False}

        strike_ball(self.hal, sol["vel"])
        self.hit_info = {
            "hit": True,
            "return_ok": True,
            "t": t,
            "hit_pos": np.asarray(hit_pos, float).copy(),
            "rack_err": float(np.linalg.norm(self.arm.racket_world - hit_pos)),
            "zone": zone_name,
            "target": target_xy,
            "vel": sol["vel"],
            "speed": sol["speed"],
            "elev_deg": sol["elev_deg"],
            "plan_err": sol["err"],
        }
        return dict(self.hit_info)
