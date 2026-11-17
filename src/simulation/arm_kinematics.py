# -*- coding: utf-8 -*-
"""机械臂（2 转 + 1 伸缩）的正逆运动学。

关节定义（与 models/match_scene.xml 一致，已用 MuJoCo 实测校验）：
    J1 = yaw   ：绕 z 轴旋转，yaw = 0 时连杆指向 +x
    J2 = pitch ：绕 y 轴旋转，⚠️【pitch 为正 → 连杆向下】，pitch 为负 → 向上
    J3 = ext   ：沿连杆方向的棱柱（伸缩）关节，行程 0 ~ stroke

为什么要加伸缩关节：
    只有 2 个旋转关节 + 1 根固定连杆时，末端只能落在【球壳】上，球壳内部到不了。
    而真实机器人（如 myCobot 280 是 6 自由度）能到达工作空间【球体内任意点】。
    加一个伸缩关节，就能用最简模型模拟 6 自由度的可达能力。

末端（球拍中心）相对肩关节的位置：
    L   = base_length + ext              （当前实际伸展长度）
    p   = L · [ cos(yaw)·cos(pitch),  sin(yaw)·cos(pitch),  -sin(pitch) ]

可达判据：
    ① base_length ≤ |p| ≤ link_length    （伸缩行程决定）
    ② |pitch| ≤ 80°
"""

import numpy as np

import constants as C

# 关节限位（与 XML 一致：J1 放宽到 ±360° 以便走最短路径，J2 是 ±80°）
PITCH_MIN = np.radians(-80.0)
PITCH_MAX = np.radians(80.0)
YAW_MIN = np.radians(-360.0)
YAW_MAX = np.radians(360.0)


# ======================================================================
# 正运动学
# ======================================================================
def fk(yaw, pitch, length):
    """末端（球拍中心）相对肩关节的位移 (3,)。

    length 是【当前实际伸展长度】= base_length + ext。
    """
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    return length * np.array([cy * cp, sy * cp, -sp], dtype=float)


def total_length(base_length, ext):
    """固定基段 + 伸缩量 = 当前伸展长度。"""
    return float(base_length) + float(ext)


def shoulder_world(chassis_xy, height=None):
    """肩关节的世界坐标 (3,)。底盘只能平面移动，所以肩高是固定的。"""
    h = C.SHOULDER_HEIGHT if height is None else height
    cx, cy = float(chassis_xy[0]), float(chassis_xy[1])
    return np.array([cx, cy, h], dtype=float)


def racket_world(chassis_xy, yaw, pitch, length):
    """由底盘位置 + 关节角 + 伸展长度，算球拍中心的世界坐标。"""
    return shoulder_world(chassis_xy) + fk(yaw, pitch, length)


# ======================================================================
# 逆运动学
# ======================================================================
def ik(target_rel, link_length, base_length, pitch_min=PITCH_MIN,
       pitch_max=PITCH_MAX, dist_tol=1e-6):
    """末端相对肩关节的目标 → (yaw, pitch, ext)。不可达返回 None。

    参数
        target_rel : 目标相对肩关节的位移 (3,)
        link_length: 最大可达距离（= base_length + 最大 ext）
        base_length: 固定基段长度（最小可达距离）
    """
    d = np.asarray(target_rel, dtype=float)
    r = float(np.hypot(d[0], d[1]))          # 水平距离
    dist = float(np.linalg.norm(d))          # 到肩关节的直线距离

    # ① 距离必须落在伸缩行程内
    if dist > link_length + dist_tol:
        return None                          # 太远，伸不到
    if dist < base_length - dist_tol:
        return None                          # 太近，缩不回来
    if dist < 1e-9:
        return None                          # 目标在肩关节上，yaw 无定义

    yaw = float(np.arctan2(d[1], d[0]))
    pitch = float(np.arctan2(-d[2], r))      # 注意负号：pitch 为正 = 向下

    # ② 俯仰限位
    if not (pitch_min - 1e-9 <= pitch <= pitch_max + 1e-9):
        return None

    ext = float(np.clip(dist - base_length, 0.0, link_length - base_length))
    return yaw, pitch, ext


def ik_world(target_world, chassis_xy, link_length, base_length, **kw):
    """给世界坐标的末端目标 → (yaw, pitch, ext)。不可达返回 None。"""
    rel = np.asarray(target_world, dtype=float) - shoulder_world(chassis_xy)
    return ik(rel, link_length, base_length, **kw)


# ======================================================================
# 可达性判断
# ======================================================================
def reachable(target_world, chassis_xy, link_length, base_length,
              ground_margin=0.0):
    """球拍能不能够到这个【世界坐标】的点。"""
    if target_world[2] < ground_margin - 1e-9:
        return False
    return ik_world(target_world, chassis_xy, link_length, base_length) is not None


def max_reach_height(chassis_xy, link_length):
    """球拍能达到的最高点（pitch = -80°）。"""
    return shoulder_world(chassis_xy)[2] - link_length * np.sin(PITCH_MIN)


# ======================================================================
# 简单自检（直接运行本文件时）
# ======================================================================
if __name__ == "__main__":
    L, B = 0.90, 0.15
    print("=== FK/IK 互逆自检（2 转 + 1 伸缩）===")
    for yaw_d, pitch_d, ext in [(0, 0, 0.0), (0, -30, 0.3), (90, 0, 0.5),
                                (180, 0, 0.0), (45, -45, 0.75), (-90, 20, 0.2)]:
        yaw, pitch = np.radians(yaw_d), np.radians(pitch_d)
        p = fk(yaw, pitch, total_length(B, ext))
        sol = ik(p, L, B)
        if sol is None:
            print(f"  yaw={yaw_d:>4}° pitch={pitch_d:>4}° ext={ext:.2f}  →  不可达")
            continue
        back = fk(sol[0], sol[1], total_length(B, sol[2]))
        print(f"  yaw={yaw_d:>4}° pitch={pitch_d:>4}° ext={ext:.2f}  "
              f"→ IK 回解 yaw={np.degrees(sol[0]):.2f}° pitch={np.degrees(sol[1]):.2f}° "
              f"ext={sol[2]:.3f}  误差 {np.linalg.norm(back - p):.2e} m")
