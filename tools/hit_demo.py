# -*- coding: utf-8 -*-
"""开环击球 Demo：让真机按预设轨迹把一个已知位置的小球打出去。

为什么"开环"就够用第一版：
    这一步要验证的是「算出来的目标点 → 机械臂真的到那儿」，
    不需要视觉。球的位置由机械臂自己定位（先把末端停到选定点，
    再把球摆到末端下方），所以不需要用尺子量任何东西。

流程：
    --place   : 末端移到击球点并停住 → 你把球摆到它下面（此时就知道球在哪了）
    （默认）   : 退到预挥位置 → 倒数 → 快速横扫过击球点 → 回原位

用法：
    # 1) 把末端挪到击球点，方便摆球
    python tools/hit_demo.py --place --point 120,-20,150

    # 2) 摆好球之后开打
    python tools/hit_demo.py --point 120,-20,150

坐标系：机械臂**底座坐标系**，单位 mm（x 前 / y 左 / z 上，底座 z=0）。
⚠ 会让机械臂快速运动。跑之前：清空周围、手放在电源开关旁。
"""

import argparse
import sys
import time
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


def _ask(prompt):
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        sys.exit("非交互环境或已中断：没有做任何操作。")


def _ok(v, n=6):
    return isinstance(v, (list, tuple)) and len(v) >= n


def read_coords(mc):
    c = mc.get_coords()
    return np.asarray(c, float) if _ok(c, 3) else None


def show(mc, label):
    c = read_coords(mc)
    if c is None:
        print(f"  ✗ {label}: 读不到坐标（-1 = 没有应答，检查屏幕 USB UART / Atom ok）")
        return None
    print(f"  {label}: {np.round(c[:3], 1).tolist()} mm")
    return c


def check_limits(cfg, pts):
    """软限位检查（用 pymycobot 的权威限位表，留 soft_margin_mm）。"""
    lim = cfg.get("limits", {}) or {}
    lo = np.asarray(lim.get("coords_min", [-281.45, -281.45, -70.0])[:3], float)
    hi = np.asarray(lim.get("coords_max", [281.45, 281.45, 412.67])[:3], float)
    m = float(cfg.get("soft_margin_mm", 5.0))
    lo, hi = lo + m, hi - m
    for name, p in pts.items():
        bad = (p < lo) | (p > hi)
        if np.any(bad):
            which = [f"{'xyz'[i]}={p[i]:.1f}" for i in range(3) if bad[i]]
            sys.exit(f"  ✗ {name} {np.round(p, 1).tolist()} mm 超出软限位"
                     f"（{', '.join(which)} 越界）\n"
                     f"    允许范围 {np.round(lo, 1).tolist()} ~ {np.round(hi, 1).tolist()}")
    return lo, hi


def settle(mc, timeout=8.0, tol=0.5):
    """等末端稳定下来。"""
    t0 = time.time()
    prev = read_coords(mc)
    while time.time() - t0 < timeout:
        time.sleep(0.2)
        cur = read_coords(mc)
        if cur is None:
            return None
        if prev is not None and float(np.linalg.norm(cur[:3] - prev[:3])) < tol:
            return cur
        prev = cur
    return prev


def precheck(mc):
    power, free = mc.is_power_on(), mc.is_free_mode()
    print(f"  上电 = {power}，自由模式 = {free}")
    if power not in (0, 1):
        sys.exit("  机械臂没有应答（-1）。请先在屏幕上选 USB UART 并按 OK、等 Atom ok。")
    if power != 1 or free != 0:
        sys.exit("  需要：已上电（power=1）且不在自由模式（free=0）。")


def countdown(n=3, what="开始"):
    print(f"\n  {what}倒计时（Ctrl+C 可中止）……")
    for i in range(n, 0, -1):
        print(f"  {i}", end="", flush=True)
        time.sleep(1.0)
    print()


# ======================================================================
def main():
    ap = argparse.ArgumentParser(description="开环击球 Demo（真机）")
    ap.add_argument("--point", type=str, required=True,
                    help="击球点，底座坐标系 mm，如 120,-20,150")
    ap.add_argument("--place", action="store_true",
                    help="只把末端停到击球点，方便摆球（不会挥击）")
    ap.add_argument("--pre-dy", type=float, default=70.0,
                    help="预挥位置相对击球点的 y 偏移 mm（默认 +70）")
    ap.add_argument("--post-dy", type=float, default=-50.0,
                    help="挥过头的 y 偏移 mm（默认 −50）")
    ap.add_argument("--swing-speed", type=int, default=30, help="挥击速度 1~100（默认 30）")
    ap.add_argument("--approach-speed", type=int, default=12, help="移动到位速度（默认 12）")
    args = ap.parse_args()

    try:
        px, py, pz = [float(v) for v in args.point.replace(" ", "").split(",")]
    except ValueError:
        sys.exit(f"--point 格式不对：{args.point!r}，应形如 120,-20,150")

    cfg = load_yaml(ROOT / "config" / "hardware.yaml")
    try:
        from pymycobot import MyCobot280
    except ImportError:
        sys.exit("需要 pymycobot：pip install pymycobot")
    try:
        mc = MyCobot280(str(cfg["port"]), str(cfg["baud"]),
                        timeout=float(cfg.get("timeout", 0.5)))
    except Exception as e:            # noqa: BLE001
        sys.exit(f"打不开串口 {cfg['port']}@{cfg['baud']}：{e}")

    try:
        return run(mc, cfg, np.array([px, py, pz]), args)
    except KeyboardInterrupt:
        print("\n\n  已中断（Ctrl+C）。机械臂停在当前位置。")
        show(mc, "当前")
        return 130
    finally:
        mc.close()


PLACE_HELP = """
  ─────────────────────────────────────────────────────────────
  现在只做一件事：**把球摆到板子会扫过的地方**

        侧视图：

              ┌──────────────────  板子（夹在夹爪里）
              │
           ┌──┴──┐
           │ 夹爪 │ ← 末端停在这里（就是 --point 指定的位置）
           └──┬──┘
              │
              │ 手臂
              ▼

                     ● 球放这里（板子下方/前方一点，用瓶盖垫着）
                       球心高度 ≈ 板子高度：
                       高了板子扫不到，低了被桌面挡住

  要点：**不用管任何数字**。末端已经停好了，你看着板子的实际
        位置把球摆到它正前方/正下方就行，摆稳后回终端按回车。
  ─────────────────────────────────────────────────────────────
"""


def run(mc, cfg, point, args):
    print("=" * 70)
    print("开环击球 Demo" + ("（摆球模式）" if args.place else ""))
    print("=" * 70)
    # 参数校验放最前面：越界就别去碰硬件
    pre = point + np.array([0.0, args.pre_dy, 0.0])
    post = point + np.array([0.0, args.post_dy, 0.0])
    lo, hi = check_limits(cfg, {"击球点": point, "预挥点": pre, "挥击终点": post})

    precheck(mc)

    start = show(mc, "当前末端")
    if start is None:
        return 1
    print(f"\n  参考点（末端会停到这里）: {np.round(point, 1).tolist()} mm")
    print(f"  软限位                    : {np.round(lo, 1).tolist()} ~ "
          f"{np.round(hi, 1).tolist()}")

    # ---------------- ① 末端移到参考点 ----------------
    print("\n  ① 末端慢慢移到参考点……")
    try:
        mc.send_coords(point.tolist(), args.approach_speed, 1)
    except Exception as e:                      # noqa: BLE001
        sys.exit(f"  ✗ 移动被拒绝：{type(e).__name__}: {e}")
    settle(mc)
    show(mc, "末端已停在")

    if args.place:
        print("\n  摆位完成（不会挥击）。")
        print(PLACE_HELP)
        return 0

    # ---------------- ② 摆球 ----------------
    print(PLACE_HELP)
    _ask("  球摆好后按回车 → ")

    # ---------------- ③ 退到预挥位置 ----------------
    print("\n  ③ 慢速退到预挥位置……")
    mc.send_coords(pre.tolist(), args.approach_speed, 1)
    settle(mc)
    show(mc, "预挥位置")
    print(f"     （相对参考点沿 +y 退了 {args.pre_dy:.0f} mm）")

    # ---------------- ④ 倒数 ----------------
    print(f"\n  ④ 准备挥击：从预挥位置横扫过参考点，到 "
          f"{np.round(post, 1).tolist()} mm")
    print(f"     挥击速度 {args.swing_speed}（越大越快）")
    countdown(3, "挥击")

    # ---------------- ⑤ 挥击 ----------------
    print("  ⑤ 挥击！")
    t0 = time.perf_counter()
    try:
        mc.send_coords(post.tolist(), args.swing_speed, 1)
    except Exception as e:                      # noqa: BLE001
        print(f"  ⚠ 挥击指令被拒绝：{type(e).__name__}: {e}")
    settle(mc, timeout=6.0)
    dt = time.perf_counter() - t0
    after = show(mc, "挥击后末端")

    # ---------------- ⑥ 回原位 ----------------
    print("\n  ⑥ 回原位（用关节角，绕开坐标上限）……")
    a0 = mc.get_angles()
    try:
        if _ok(a0):
            mc.send_angles(list(a0), args.approach_speed)
            settle(mc, timeout=8.0)
    except Exception as e:                      # noqa: BLE001
        print(f"  ⚠ 回位失败：{type(e).__name__}: {e}")
    show(mc, "结束末端")

    # ---------------- 报告 ----------------
    print()
    print("=" * 70)
    print(f"  挥击耗时 {dt:.2f} s（含通讯与加减速）")
    if after is not None:
        d = float(np.linalg.norm(after[:3] - post[:3]))
        print(f"  终点到位误差 {d:.1f} mm")
    print()
    print("  球被打飞了吗？")
    print("    打到了 → 这条链路（目标点 → 真的到那儿）在真机上通了")
    print("    没打到 → 按下面顺序调：")
    print("      1) 球的高低不对   ：球心要和板子同高，别高过板子")
    print("      2) 球的横向位置偏 ：把球往挥击路径中间挪一点")
    print("      3) 只是推了一下   ：加大 --swing-speed（试 40、50）")
    print("      4) 板子夹不紧     ：先跑 tools/gripper.py --status 看开度")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
