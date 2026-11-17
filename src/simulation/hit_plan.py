# -*- coding: utf-8 -*-
"""拦截落点规划（M4）：从 M3 的预测轨迹里挑一个"机器人来得及够到"的拦截点。

输入：
    预测轨迹 traj (N,3) —— 来自 physics.rollout（M2）
    当前底盘位置          —— 来自 ChassisController
输出：
    InterceptPlan(pos, t_hit, chassis_target, ...) 或 None（够不到就放球）

核心约束（三个都要满足）：
    ① 竖直可达：|球高 − 肩高| ≤ reach
    ② 水平可达：底盘跑到最近的可达位置后，水平距离 ≤ √(reach² − 竖直偏差²)
    ③ 来得及 ：底盘按 chassis.yaml 的速度/加速度，能在 t_hit 前赶到

⚠️ 重要：`reach` 是"臂能伸到多远"，直接决定机器人能覆盖多大一片场地。
   config/arm.yaml 里的 link_length 就是它。
   课程给的是 0.90 m，而真实机器人 myCobot 280 M5 只有 0.28 m —— 差别巨大。
"""

from dataclasses import dataclass

import numpy as np

import constants as C


# ======================================================================
@dataclass
class InterceptPlan:
    """一个拦截方案。"""
    pos: np.ndarray              # 拦截点世界坐标 (3,)
    t_hit: float                 # 从现在算起，还有多久要打到 (s)
    chassis_target: np.ndarray   # 底盘该去的位置 (2,)
    travel_time: float           # 底盘赶过去要多久 (s)
    margin: float                # 提前量 = t_hit − travel_time (s)，越大越从容
    horiz_dist: float            # 底盘到位后，肩关节到球的水平距离 (m)
    score: float                 # 综合评分（越大越好）
    idx: int                     # 在预测轨迹里的下标

    def __repr__(self):
        return (f"InterceptPlan(pos={np.round(self.pos, 3).tolist()}, "
                f"t_hit={self.t_hit:.3f}s, margin={self.margin:.3f}s, "
                f"score={self.score:.3f})")


# ======================================================================
class InterceptPlanner:
    """给一个机器人做拦截规划。

    参数
        profile      : chassis.yaml 里的档位（sponge）
        home_xy      : 机器人底盘的 home 位置
        reach        : 臂的最大可达半径 (m)  ← 关键参数
        shoulder_z   : 肩关节离地高度 (m)
        height_band  : 舒服的击球高度区间 (m, m)
        traj_dt      : 预测轨迹的采样间隔 (s)
    """

    def __init__(self, profile, home_xy, reach, shoulder_z=C.SHOULDER_HEIGHT,
                 height_band=(0.6, 1.4), traj_dt=0.01,
                 ground_z=0.0, min_height=0.15,
                 w_margin=1.0, w_height=0.6, w_horiz=0.4):
        self.profile = profile
        self.home = np.asarray(home_xy, dtype=float)
        self.reach = float(reach)
        self.shoulder_z = float(shoulder_z)
        self.height_band = height_band
        self.traj_dt = float(traj_dt)
        self.ground_z = float(ground_z)
        self.min_height = float(min_height)      # 太贴地的球不接

        self.w_margin = w_margin
        self.w_height = w_height
        self.w_horiz = w_horiz

        # 底盘可达的世界范围
        self.lim_lo = np.array([profile["x_range"][0],
                                profile["y_range"][0]], dtype=float) + self.home
        self.lim_hi = np.array([profile["x_range"][1],
                                profile["y_range"][1]], dtype=float) + self.home

    # ------------------------------------------------------------------
    # 底盘能力
    # ------------------------------------------------------------------
    def clamp_to_footprint(self, xy):
        """把目标夹到底盘能到的范围内。"""
        return np.clip(np.asarray(xy, dtype=float), self.lim_lo, self.lim_hi)

    def travel_time(self, from_xy, to_xy):
        """按梯形速度曲线估算底盘赶路时间。

            加速到 v_max 再匀速：d ≤ v²/a 时是三角形，t = 2√(d/a)
                                否则        t = d/v + v/a
        """
        d = float(np.linalg.norm(np.asarray(to_xy, float) - np.asarray(from_xy, float)))
        if d < 1e-9:
            return 0.0
        v = min(self.profile["max_vx"], self.profile["max_vy"])
        a = float(self.profile["max_accel"])
        if d <= v * v / a:
            return 2.0 * np.sqrt(d / a)
        return d / v + v / a

    # ------------------------------------------------------------------
    # 单点可达性
    # ------------------------------------------------------------------
    def check_point(self, pos, from_xy, t_hit):
        """检查某个拦截点是否可行。可行返回 (chassis_target, travel, horiz)，否则 None。"""
        pos = np.asarray(pos, dtype=float)

        # 太贴地的球不接
        if pos[2] < self.ground_z + self.min_height:
            return None

        # ① 竖直可达：肩高到球高的差不能超过臂长
        dz = pos[2] - self.shoulder_z
        if abs(dz) > self.reach:
            return None

        # ② 水平可达半径（球面截面）
        r_h_allowed = float(np.sqrt(max(self.reach ** 2 - dz ** 2, 0.0)))

        # 底盘跑到离球最近的可达点
        tgt = self.clamp_to_footprint(pos[:2])
        horiz = float(np.linalg.norm(tgt - pos[:2]))
        if horiz > r_h_allowed:
            return None

        # ③ 来得及吗
        travel = self.travel_time(from_xy, tgt)
        if travel > t_hit:
            return None

        return tgt, travel, horiz

    # ------------------------------------------------------------------
    # 单点评分
    # ------------------------------------------------------------------
    def _height_pref(self, z):
        """高度偏好：落在舒服区间内给 1，越偏离越低。"""
        lo, hi = self.height_band
        mid, half = (lo + hi) / 2.0, (hi - lo) / 2.0
        return float(max(0.0, 1.0 - abs(z - mid) / max(half, 1e-9)))

    def _score(self, pos, margin, horiz):
        return (self.w_margin * min(margin, 1.0)
                + self.w_height * self._height_pref(pos[2])
                - self.w_horiz * (horiz / max(self.reach, 1e-9)))

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def plan(self, traj, from_xy=None, t_offset=0.0):
        """从预测轨迹里挑最好的拦截点。全都不可行返回 None。

        参数
            traj     : (N,3) 位置序列，来自 physics.rollout
            from_xy  : 底盘当前位置；默认用 home
            t_offset : 当前已经飞了多久（轨迹起点的时间偏移）
        """
        traj = np.asarray(traj, dtype=float)
        if len(traj) < 2:
            return None
        from_xy = self.home if from_xy is None else np.asarray(from_xy, float)

        best = None
        for i in range(1, len(traj)):
            p = traj[i]
            t_hit = t_offset + i * self.traj_dt

            ok = self.check_point(p, from_xy, t_hit)
            if ok is None:
                # 球已经掉到接近地面，后面的点只会更低，直接结束
                if p[2] < self.ground_z + self.min_height:
                    break
                continue

            tgt, travel, horiz = ok
            margin = t_hit - travel
            score = self._score(p, margin, horiz)

            if best is None or score > best.score:
                best = InterceptPlan(
                    pos=p.copy(), t_hit=t_hit, chassis_target=tgt.copy(),
                    travel_time=travel, margin=margin, horiz_dist=horiz,
                    score=score, idx=i)

        return best

    # ------------------------------------------------------------------
    def feasible_count(self, traj, from_xy=None, t_offset=0.0):
        """统计轨迹上有多少个点可行（用于分析可达性覆盖）。"""
        traj = np.asarray(traj, dtype=float)
        from_xy = self.home if from_xy is None else np.asarray(from_xy, float)
        n = 0
        for i in range(1, len(traj)):
            t_hit = t_offset + i * self.traj_dt
            if self.check_point(traj[i], from_xy, t_hit) is not None:
                n += 1
        return n
