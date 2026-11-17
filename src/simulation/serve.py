# -*- coding: utf-8 -*-
"""发球：三种球路，从指定一侧打向对方半场。

以【左机器人发球】为模板（从 x>0 打向 x<0），
右机器人发球时把 x 方向整体镜像即可。
"""

import numpy as np

import constants as C
import physics

# 三种球路：位置 + 初速度（左机器人视角）
# ⚠️ 发球必须能【越过球网】（网顶 1.524 m），否则会撞网弹回自己半场。
SERVE_TYPES = {
    "high_clear": {          # 高远球：又高又深，给对手充足时间
        "pos": (2.2, 0.0, 1.30),
        "vel": (-8.0, 0.0, 7.0),
        "weight": 0.45,
        "desc": "高远球",
    },
    "fast_flat": {           # 平快球：低平快速，压缩对手反应时间
        "pos": (2.2, 0.0, 1.70),
        "vel": (-13.0, 0.0, 3.0),
        "weight": 0.30,
        "desc": "平快球",
    },
    "net_drop": {            # 网前球：慢速高弧，落点靠近球网
        "pos": (2.2, 0.0, 1.50),
        "vel": (-6.0, 0.0, 5.5),
        "weight": 0.25,
        "desc": "网前球",
    },
}


def serve_names():
    return list(SERVE_TYPES.keys())


def pick_serve_type(rng=None):
    """按权重随机挑一种球路。"""
    rng = np.random.default_rng() if rng is None else rng
    names = serve_names()
    w = np.array([SERVE_TYPES[n]["weight"] for n in names], dtype=float)
    return names[int(rng.choice(len(names), p=w / w.sum()))]


def serve_state(serve_type, server_side):
    """返回发球时的 (位置, 速度)。右机器人发球时把 x 整体镜像。"""
    if serve_type not in SERVE_TYPES:
        raise KeyError(f"未知球路 {serve_type}，可选：{serve_names()}")
    s = SERVE_TYPES[serve_type]
    pos = np.array(s["pos"], dtype=float)
    vel = np.array(s["vel"], dtype=float)
    if server_side == "right":
        pos[0] = -pos[0]
        vel[0] = -vel[0]
    return pos, vel


def describe(serve_type):
    return SERVE_TYPES[serve_type]["desc"]


# ----------------------------------------------------------------------
if __name__ == "__main__":
    from config import load_yaml
    from pathlib import Path
    phys = load_yaml(Path(__file__).resolve().parents[2] / "config" / "physics.yaml")

    print(f"{'球路':<10}{'发球方':<8}{'落点 x':>8}{'飞行(s)':>8}"
          f"{'过网高度(m)':>12}{'过网余量':>10}{'落点在对方半场':>16}")
    print("-" * 76)
    for name in serve_names():
        for side in ("left", "right"):
            pos, vel = serve_state(name, side)
            traj = physics.rollout(pos, vel, phys)
            land = traj[-1]

            # 球过 x=0 时的高度（线性插值）
            z_at_net = float("nan")
            for i in range(1, len(traj)):
                if traj[i - 1, 0] * traj[i, 0] <= 0.0:
                    x0, x1 = traj[i - 1, 0], traj[i, 0]
                    a = x0 / (x0 - x1) if abs(x0 - x1) > 1e-12 else 0.0
                    z_at_net = float(traj[i - 1, 2] + a * (traj[i, 2] - traj[i - 1, 2]))
                    break

            other = "right" if side == "left" else "left"
            ok_side = (land[0] < 0) if other == "right" else (land[0] > 0)
            margin = z_at_net - C.NET_HEIGHT
            print(f"{describe(name):<10}{side:<8}{land[0]:>8.2f}"
                  f"{len(traj) * phys['rollout_dt']:>8.2f}{z_at_net:>12.2f}"
                  f"{margin:>+10.2f}{'✅' if (ok_side and margin > 0) else '❌':>16}")
