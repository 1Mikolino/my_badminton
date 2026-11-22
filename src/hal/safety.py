# -*- coding: utf-8 -*-
"""运动安全：环境包络（工作空间安全盒）。

## 为什么需要这个文件

`pymycobot` 的限位表（`RobotLimit()['MyCobot280']`）只描述**机器人自身**能到哪
（各关节角度范围、末端坐标的立方体范围），**完全不含"周围有什么"**。

> 事故记录（2026.11.22）：按底座坐标 `x=+120 mm` 走了一条 290 mm 的直线，
> 机械臂撞到墙上，只能强行断电。坐标在机器人坐标系里完全合法，
> 但物理上就是朝墙走。根因：软件对物理环境一无所知。

## 约定

`config/hardware.yaml` 里的 `workspace` 段是**人工标定**的安全盒
（机械臂**底座坐标系**，单位 mm）：

    workspace:
      enabled: true
      x_min: ...   x_max: ...
      y_min: ...   y_max: ...
      z_min: ...   z_max: ...

**故意不提供默认值**：只要 `enabled` 不是 true、或者任何一个界是 null，
`check_workspace()` 就抛 `WorkspaceNotConfigured`，所有运动一律拒绝。
宁可不能用，也不能靠猜一个"大概安全"的盒子——那等于假安全。

标定方法见 `tools/workspace.py`。
"""

import numpy as np

_KEYS = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")


class WorkspaceNotConfigured(RuntimeError):
    """环境包络没配置（或没配全），因此拒绝任何运动。"""


def load_workspace(cfg):
    """读出安全盒；没配置或没配全就返回 None。"""
    ws = (cfg or {}).get("workspace") or {}
    if not ws.get("enabled"):
        return None
    if any(ws.get(k) is None for k in _KEYS):
        return None
    return ws


def workspace_bounds(ws):
    lo = np.array([float(ws["x_min"]), float(ws["y_min"]), float(ws["z_min"])])
    hi = np.array([float(ws["x_max"]), float(ws["y_max"]), float(ws["z_max"])])
    return lo, hi


def check_workspace(cfg, points, names=None, margin_mm=0.0):
    """检查一批点是否都落在人工标定的安全盒内。

    Args:
        cfg      : config/hardware.yaml 的内容
        points   : {名字: (3,) 或 [(3,), ...]}，单位 mm，底座坐标系
        margin_mm: 再往内收多少（保守量）

    Raises:
        WorkspaceNotConfigured : 安全盒没配置 → **不允许运动**
        ValueError             : 有点跑到盒子外面
    """
    ws = load_workspace(cfg)
    if ws is None:
        raise WorkspaceNotConfigured(
            "环境安全包络（workspace）没有配置，所以拒绝运动。\n"
            "  原因：pymycobot 的限位只管'机器人能到哪'，不知道'周围有墙'。\n"
            "  做法（必须人工做，不能猜）：\n"
            "    1) 手动把末端挪到工作区的四个角与上下限，记下 get_coords() 读数\n"
            "    2) 取一个确定不撞墙、不压桌面的盒子，填进 config/hardware.yaml 的 workspace 段\n"
            "    3) 把 enabled 改成 true\n"
            "  参考：python tools/workspace.py --help")

    lo, hi = workspace_bounds(ws)
    lo = lo + margin_mm
    hi = hi - margin_mm
    if np.any(lo >= hi):
        raise ValueError(f"安全盒内收 {margin_mm} mm 之后没有体积了：{lo.tolist()} ~ {hi.tolist()}")

    names = names or {}
    for i, (name, val) in enumerate(points.items()):
        arr = np.asarray(val, float)
        pts = arr.reshape(-1, 3) if arr.ndim == 2 else arr.reshape(1, 3)
        bad = np.any((pts < lo) | (pts > hi), axis=1)
        if np.any(bad):
            k = int(np.argmax(bad))
            p = pts[k]
            which = ", ".join(
                f"{'xyz'[j]}={p[j]:.1f}" for j in range(3) if p[j] < lo[j] or p[j] > hi[j])
            raise ValueError(
                f"{name} {np.round(p, 1).tolist()} mm 跑到环境安全盒外面（{which} 越界）。\n"
                f"  安全盒范围：{np.round(lo, 1).tolist()} ~ {np.round(hi, 1).tolist()} mm\n"
                f"  这是你标定的物理工作区，越界意味着可能撞到墙/桌子/其他东西。")
    return lo, hi
