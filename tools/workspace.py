# -*- coding: utf-8 -*-
"""标定"环境安全盒"（工作空间包络）。

为什么必须人工做：
    pymycobot 的限位只描述"机器人关节能到哪"，**不知道周围有墙**。
    2026.11.22 事故：按底座坐标 x=+120 mm 走了一条 290 mm 的直线，
    机械臂撞到墙上只能强行断电。坐标在机器人坐标系里完全合法，
    物理上却是朝墙走。所以必须由你亲眼确认出一个"绝对安全"的盒子。

流程（本工具全程只读，不会让机械臂动）：

    1) 用手把它摆到工作区的一个角落，运行 --probe，记下读数
       （机械臂断电时是软的，可以手掰；或通电后用自由模式）
    2) 把 4 个水平角 + 上/下两个高度都探一遍
    3) 自己取一个往里收了不少的盒子（保守），填进 config/hardware.yaml 的 workspace
    4) 把 enabled 改成 true
    5) 跑 --check 复核

用法：
    python tools/workspace.py --probe      # 读当前末端位置（mm）
    python tools/workspace.py --check      # 检查已配置的盒子是否自洽
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "simulation"))
sys.path.insert(0, str(ROOT / "src"))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from config import load_yaml
from hal.safety import (_KEYS, WorkspaceNotConfigured, check_workspace,
                        load_workspace, workspace_bounds)


def probe(cfg):
    try:
        from pymycobot import MyCobot280
    except ImportError:
        sys.exit("需要 pymycobot：pip install pymycobot")
    try:
        mc = MyCobot280(str(cfg["port"]), str(cfg["baud"]),
                        timeout=float(cfg.get("timeout", 0.5)))
    except Exception as e:              # noqa: BLE001
        sys.exit(f"打不开串口 {cfg['port']}@{cfg['baud']}：{e}")
    try:
        if mc.is_power_on() not in (0, 1):
            sys.exit("  机械臂没有应答（-1）。屏幕选 USB UART / 按 OK / 等 Atom ok。")
        c = mc.get_coords()
        if not isinstance(c, (list, tuple)) or len(c) < 3:
            sys.exit(f"  读不到坐标（{c!r}）。")
        p = np.asarray(c[:3], float)
        print(f"  当前末端（底座坐标系）: x={p[0]:+.1f}  y={p[1]:+.1f}  z={p[2]:+.1f} mm")
        ws = load_workspace(cfg)
        if ws is None:
            print("  环境安全盒: 未配置（现在任何运动都会被拒绝，这是对的）")
            return 0
        lo, hi = workspace_bounds(ws)
        print(f"  已配置安全盒: {np.round(lo, 1).tolist()} ~ {np.round(hi, 1).tolist()}")
        inside = bool(np.all(p >= lo) and np.all(p <= hi))
        print(f"  该点在盒内: {inside}")
        return 0
    finally:
        mc.close()


def check(cfg):
    ws = load_workspace(cfg)
    if ws is None:
        print("  环境安全盒未配置或没配全。")
        missing = [k for k in _KEYS if not (cfg.get("workspace") or {}).get(k) is not None]
        if missing:
            print(f"  缺这些界: {missing}")
        print("  在 config/hardware.yaml 的 workspace 段填好并把 enabled 改成 true。")
        return 2

    lo, hi = workspace_bounds(ws)
    print(f"  安全盒: {np.round(lo, 1).tolist()} ~ {np.round(hi, 1).tolist()} mm")
    ok = True
    for i, ax in enumerate("xyz"):
        span = hi[i] - lo[i]
        if span <= 0:
            print(f"  ✗ {ax} 轴上下界反了或相等（{lo[i]:.1f} ~ {hi[i]:.1f}）")
            ok = False
        else:
            print(f"  {ax} 轴跨度 {span:.1f} mm")
    if not ok:
        return 1

    # 和机器人自身的硬限位比一比
    lim = cfg.get("limits", {}) or {}
    cmin = np.asarray(lim.get("coords_min", [-281.45, -281.45, -70.0])[:3], float)
    cmax = np.asarray(lim.get("coords_max", [281.45, 281.45, 412.67])[:3], float)
    if np.any(lo < cmin) or np.any(hi > cmax):
        print(f"  ⚠ 安全盒超出了机器人硬限位 {cmin.tolist()} ~ {cmax.tolist()}")
        print(f"    超出部分不会生效（机器人到不了），建议收进硬限位内。")

    try:
        check_workspace(cfg, {"盒心": (lo + hi) / 2.0})
    except WorkspaceNotConfigured as e:
        print(f"  ✗ {e}")
        return 2
    print("  ✓ 盒子自洽，check_workspace() 可用。")
    return 0


def main():
    ap = argparse.ArgumentParser(description="标定/检查环境安全盒")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--probe", action="store_true", help="读当前末端位置（只读）")
    g.add_argument("--check", action="store_true", help="检查已配置的安全盒")
    args = ap.parse_args()

    cfg = load_yaml(ROOT / "config" / "hardware.yaml")
    print("=" * 66)
    print("环境安全盒（工作空间包络）")
    print("=" * 66)
    return probe(cfg) if args.probe else check(cfg)


if __name__ == "__main__":
    sys.exit(main())
