# -*- coding: utf-8 -*-
"""回球策略：给定击球点与目标区域，解出一个能把球打过去的初速度。

真实羽毛球的阻力很强，没有解析解，所以这里用【小规模暴力搜索】：
在一小组候选初速度里，用 physics.rollout 实际外推一遍，
挑落点最接近目标区的那个。

代价：每个候选一次 rollout（约 40 ms），9 个候选约 0.36 s。
只在判定命中时算一次，不影响控制循环。
"""

import numpy as np

import constants as C
import physics
from scene_setup import jid


# ======================================================================
def pick_target_zone(zones_cfg, rng=None, side="left"):
    """从 target_zones.yaml 里按优先级挑一个目标区，返回其中心点 (2,)。"""
    zones = zones_cfg["zones"]
    names = list(zones.keys())
    weights = np.array([float(zones[n].get("priority", 1.0)) for n in names])
    if rng is None:
        rng = np.random.default_rng()
    name = names[int(rng.choice(len(names), p=weights / weights.sum()))]
    z = zones[name]
    cx = 0.5 * (z["x"][0] + z["x"][1])
    cy = 0.5 * (z["y"][0] + z["y"][1])
    return name, np.array([cx, cy])


def mirror_zones(zones_cfg):
    """把目标区镜像到另一半场。

    target_zones.yaml 里定义的是 x<0 的半场（左机器人打过去的方向）。
    右机器人要打向 x>0，所以把 x、y 都取反即可。
    """
    out = {"zones": {}}
    for name, z in zones_cfg["zones"].items():
        out["zones"][name] = {
            "x": [-z["x"][1], -z["x"][0]],
            "y": [-z["y"][1], -z["y"][0]],
            "priority": float(z.get("priority", 1.0)),
        }
    return out


def solve_return_velocity(hit_pos, target_xy, phys,
                          speeds=(7.0, 10.0, 13.0),
                          elevs_deg=(15.0, 25.0, 35.0)):
    """搜索一个从 hit_pos 打到 target_xy 的初速度。

    偏向【更高的弧线】：同样的落点，高弧线飞行时间更长，
    给对手留出跑位时间，回合才打得起来（否则一拍就结束）。

    返回 dict(vel, err, landing, speed, elev_deg)；全部失败返回 None。
    """
    hit_pos = np.asarray(hit_pos, dtype=float)
    target_xy = np.asarray(target_xy, dtype=float)

    yaw = float(np.arctan2(target_xy[1] - hit_pos[1],
                           target_xy[0] - hit_pos[0]))

    best = None
    cands = []
    for v in speeds:
        for e_deg in elevs_deg:
            e = np.radians(e_deg)
            vel = v * np.array([np.cos(yaw) * np.cos(e),
                                np.sin(yaw) * np.cos(e),
                                np.sin(e)])
            traj = physics.rollout(hit_pos, vel, phys)
            land = traj[-1]
            # ⚠️ 必须真的落地：高弧线可能飞超过 2 s 前瞻，那时的"末点"
            #    只是空中截断点，拿它算落点毫无意义。
            if land[2] > 1e-6:
                continue
            err = float(np.hypot(land[0] - target_xy[0], land[1] - target_xy[1]))
            cands.append({
                "vel": vel, "err": err, "landing": land.copy(),
                "speed": float(v), "elev_deg": float(e_deg),
                "yaw_deg": float(np.degrees(yaw)),
                "flight": float(len(traj) * phys["rollout_dt"]),
            })

    if not cands:
        return None

    # 在落点够准的候选里，挑【飞行时间最长】的：
    # 同样打到目标区，高弧线给对手留出跑位时间，回合才打得起来。
    min_err = min(c["err"] for c in cands)
    good = [c for c in cands if c["err"] <= min_err + 0.5]
    best = max(good, key=lambda c: c["flight"])
    return best


# ======================================================================
def strike_ball(hal, vel):
    """把球的速度改成回球速度（位置保持不变），通过 HAL 下发。

    真机后端里这个动作没有意义 —— 真机回球只能靠球拍真实接触，
    所以 RealBackend 的 `set_ball_state` 应当抛 NotImplementedError。
    """
    pos, _ = hal.ball_state()
    hal.set_ball_state(pos, np.asarray(vel, dtype=float))
