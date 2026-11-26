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


def _ask(prompt):
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        sys.exit("非交互环境或已中断：没有写入任何东西。")


def _ask_num(prompt, default=None):
    while True:
        tail = f"（默认 {default}）" if default is not None else ""
        raw = _ask(f"  {prompt}{tail} : ")
        if not raw and default is not None:
            return float(default)
        try:
            return float(raw)
        except ValueError:
            print("    请输入数字（mm）")


def init(cfg_path, cfg):
    """交互式生成安全盒，并就地写回 config/hardware.yaml。

    只需要尺子量和目测，**机械臂完全不用动**（断电做也行）。
    """
    print("  用尺子量下面几个距离（单位 mm）。机械臂不用动，断电做也行。")
    print("  坐标系：x 正 = 底座正前方，y 正 = 左，z = 高度（桌面上为 0）")
    print()
    front = _ask_num("① 底座中心 → 正前方最近的障碍（墙/床架）距离")
    back = _ask_num("② 底座中心 → 正后方最近的障碍距离")
    left = _ask_num("③ 底座中心 → 正左方最近的障碍距离")
    right = _ask_num("④ 底座中心 → 正右方最近的障碍距离")
    above = min(_ask_num("⑤ 桌面上方 → 最近的上方遮挡（床板下沿/架子）高度"), 412.0)
    near = _ask_num("⑥ 末端最低离桌面多少 mm 算安全（防止压桌面）", 40.0)
    margin = _ask_num("⑦ 每个方向再留多少余量 mm（保守量）", 60.0)

    for name, v in (("前方", front), ("后方", back), ("左方", left),
                    ("右方", right), ("上方", above)):
        if v - margin <= 0:
            sys.exit(f"  ✗ {name}距离 {v} mm 减去余量 {margin} 之后没有空间了。"
                     f"请重新量，或减小余量。")

    ws = {
        "enabled": True,
        "x_min": round(-(back - margin), 1),
        "x_max": round(front - margin, 1),
        "y_min": round(-(right - margin), 1),
        "y_max": round(left - margin, 1),
        "z_min": round(near, 1),
        "z_max": round(above - margin, 1),
    }

    # 与机器人硬限位取交集（超出机器人能力的部分没有意义）
    lim = cfg.get("limits", {}) or {}
    cmin = np.asarray(lim.get("coords_min", [-281.45, -281.45, -70.0])[:3], float)
    cmax = np.asarray(lim.get("coords_max", [281.45, 281.45, 412.67])[:3], float)
    lo = np.array([ws["x_min"], ws["y_min"], ws["z_min"]])
    hi = np.array([ws["x_max"], ws["y_max"], ws["z_max"]])
    lo2, hi2 = np.maximum(lo, cmin), np.minimum(hi, cmax)
    if np.any(lo2 != lo) or np.any(hi2 != hi):
        print("\n  注意：部分边界超出机器人自身能力，已收进硬限位内：")
        print(f"    你的测量: {np.round(lo, 1).tolist()} ~ {np.round(hi, 1).tolist()}")
        print(f"    收进后  : {np.round(lo2, 1).tolist()} ~ {np.round(hi2, 1).tolist()}")
    ws["x_min"], ws["y_min"], ws["z_min"] = (float(v) for v in lo2)
    ws["x_max"], ws["y_max"], ws["z_max"] = (float(v) for v in hi2)

    if np.any(lo2 >= hi2):
        sys.exit(f"  ✗ 算出来的盒子没有体积：{np.round(lo2, 1).tolist()} ~ "
                 f"{np.round(hi2, 1).tolist()}")

    print("\n  将要写入的安全盒：")
    print(f"    x: {ws['x_min']:+.1f} ~ {ws['x_max']:+.1f} mm")
    print(f"    y: {ws['y_min']:+.1f} ~ {ws['y_max']:+.1f} mm")
    print(f"    z: {ws['z_min']:+.1f} ~ {ws['z_max']:+.1f} mm")
    print("  ⚠ 这是「绝对不允许越界」的盒子，不是「能到的最远范围」。")
    print("    拿不准就往小里给，以后可以随时重跑本命令放大。")
    if _ask("\n  确认写入 config/hardware.yaml？输入 WRITE ：") != "WRITE":
        print("  已取消，没有写入。")
        return 0

    _patch_workspace(cfg_path, ws)
    print(f"\n  ✓ 已写入 {cfg_path}")
    print("  复核：python tools/workspace.py --check")
    return 0


def _patch_workspace(cfg_path, ws):
    """只替换 workspace: 段里的 7 个标量，保留文件其余内容和注释。"""
    path = Path(cfg_path)
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    try:
        start = next(i for i, ln in enumerate(lines) if ln.strip() == "workspace:")
    except StopIteration:
        sys.exit("  配置文件里找不到 workspace: 段，请手动添加。")

    values = dict(ws)
    values["enabled"] = "true"
    seen = set()
    for i in range(start + 1, len(lines)):
        ln = lines[i]
        stripped = ln.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not ln.startswith((" ", "\t")):
            break                                   # 出了 workspace 段
        key = stripped.split(":", 1)[0].strip()
        if key in values:
            indent = ln[:len(ln) - len(ln.lstrip())]
            lines[i] = f"{indent}{key}: {values[key]}"
            seen.add(key)

    missing = [k for k in ("enabled", "x_min", "x_max", "y_min", "y_max",
                           "z_min", "z_max") if k not in seen]
    if missing:
        sys.exit(f"  workspace 段里缺这些键，没法安全替换：{missing}")

    backup = path.with_suffix(path.suffix + ".bak")
    backup.write_text(text, encoding="utf-8")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  （原文件已备份到 {backup.name}）")


def main():
    ap = argparse.ArgumentParser(description="标定/检查环境安全盒")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--probe", action="store_true", help="读当前末端位置（只读）")
    g.add_argument("--check", action="store_true", help="检查已配置的安全盒")
    g.add_argument("--init", action="store_true",
                   help="交互式标定并写入配置（只用尺子，机械臂不用动）")
    args = ap.parse_args()

    cfg_path = ROOT / "config" / "hardware.yaml"
    cfg = load_yaml(cfg_path)
    print("=" * 66)
    print("环境安全盒（工作空间包络）")
    print("=" * 66)
    if args.probe:
        return probe(cfg)
    if args.init:
        return init(cfg_path, cfg)
    return check(cfg)


if __name__ == "__main__":
    sys.exit(main())
