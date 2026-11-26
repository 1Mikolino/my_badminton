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
    ap.add_argument("--dry-run", action="store_true",
                    help="空挥：不用摆球，直接挥一次并记录轨迹/算精度")
    ap.add_argument("--yes", action="store_true",
                    help="跳过人工确认（只有调用者明确获得授权时才能用）")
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

    # ① 先在**不碰硬件**的前提下把所有几何检查做完：
    #    坐标限位、可达性、环境安全盒。任何一项不过就直接退出，
    #    串口不会被打开，机械臂收不到一个字节。
    point = np.array([px, py, pz], dtype=float)
    plan = validate(cfg, point, args)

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
        return run(mc, cfg, point, args, plan)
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


def record_path_threaded(mc, run_fn, duration=8.0, period=0.010, max_fail=40):
    """后台线程持续采样，主线程执行运动指令。

    为什么需要线程：实测 `send_coords` 是**阻塞**的（它会等到动作走完才返回，
    一次 120 mm 的挥击要 ~1.5 s）。如果等它返回再开始采样，挥击已经结束，
    录到的只是静止段（第一版就只录到 16.8 mm，而实际走了 120 mm）。
    pymycobot 默认 thread_lock=True，所以另一线程读 get_coords 是安全的。
    """
    import threading

    stop = threading.Event()
    data = {"ts": [], "ps": [], "fails": 0, "dropped": False}
    t0 = time.perf_counter()

    def worker():
        while not stop.is_set() and (time.perf_counter() - t0) < duration:
            c = read_coords(mc)
            if c is None:
                data["fails"] += 1
                if data["fails"] > max_fail:
                    data["dropped"] = True
                    break
                time.sleep(period)
                continue
            data["fails"] = 0
            data["ts"].append(time.perf_counter() - t0)
            data["ps"].append(np.asarray(c[:3], float).copy())
            time.sleep(period)

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    time.sleep(0.05)                 # 让采样先跑起来
    t_move = time.perf_counter()
    try:
        run_fn()
    finally:
        move_time = time.perf_counter() - t_move
        time.sleep(0.35)             # 多录一点结束后的稳定段
        stop.set()
        th.join(timeout=3.0)
    return (np.asarray(data["ts"]), np.asarray(data["ps"]),
            move_time, data["dropped"])


def analyze_path(ts, ps, point):
    """把轨迹变成几个能判断成败的数字。"""
    out = {}
    if len(ts) < 5:
        return out
    dt = np.diff(ts)
    seg = np.linalg.norm(np.diff(ps, axis=0), axis=1)
    out["samples"] = len(ts)
    out["dt_mean_ms"] = float(np.mean(dt) * 1000)
    out["dt_min_ms"] = float(np.min(dt) * 1000)
    out["speed_max"] = float(np.max(seg / np.maximum(dt, 1e-6)))        # mm/s
    out["path_len"] = float(np.sum(seg))
    target = np.asarray(point, float)
    d_point = np.linalg.norm(ps - target, axis=1)
    i = int(np.argmin(d_point))
    out["min_dist"] = float(d_point[i])
    out["min_dist_t"] = float(ts[i])
    out["closest_xyz"] = ps[i].copy()
    out["closest_target"] = target.copy()
    out["closest_err_xyz"] = (ps[i] - target).copy()
    # 经过目标点附近时的速度
    j = np.argsort(d_point)[:3]
    out["speed_near"] = float(np.mean(seg[np.clip(j, 0, len(seg) - 1)]
                                       / np.maximum(dt[np.clip(j, 0, len(dt) - 1)], 1e-6)))
    out["end_err"] = float(np.linalg.norm(ps[-1] - target))
    # 采样是否足够判断路径：运动时固件常常不回 get_coords（每次等到超时），
    # 于是相邻采样点之间可能隔了几十毫米，这时候"离参考点最近多少"只是采样伪影，
    # 不能据此说"路径偏了"。
    out["max_gap"] = float(np.max(seg)) if len(seg) else 0.0
    out["undersampled"] = bool(out["max_gap"] > 20.0)
    return out


def save_plot(ts, ps, pre, point, post, out_png):
    """俯视轨迹图，方便肉眼确认挥击路径。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    if len(ps):
        ax.plot(ps[:, 0], ps[:, 1], "-", lw=2.0, color="#2980b9", label="实际轨迹")
        ax.plot(ps[0, 0], ps[0, 1], "o", ms=7, color="#27ae60", label="起点")
        ax.plot(ps[-1, 0], ps[-1, 1], "s", ms=7, color="#8e44ad", label="终点")
    for name, p, c in (("预挥点", pre, "#f39c12"), ("球的位置(虚拟)", point, "#c0392b"),
                       ("挥击终点", post, "#7f8c8d")):
        ax.plot(p[0], p[1], "x", ms=12, mew=2.5, color=c, label=name)
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title("挥击轨迹（俯视，机械臂底座坐标系）")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5, loc="best")
    fig.tight_layout()
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_png


def with_orientation(xyz, orient):
    """send_coords 要 6 个值：位置 3 个 + 朝向 3 个。朝向沿用当前姿态。"""
    return [float(xyz[0]), float(xyz[1]), float(xyz[2]),
            float(orient[0]), float(orient[1]), float(orient[2])]


# 实测：零位时末端在 [−0.7, −20.1, 413.3] mm 且手臂竖直，
# 而型号臂长 282 mm，所以肩关节约在 [0, −20, 131] mm。
SHOULDER_MM = np.array([0.0, -20.0, 131.0])
REACH_MM = 282.0
REACH_MIN_MM = 30.0


def check_reach(pts):
    """粗查可达性：目标点离肩关节的距离必须落在 [30, 282] mm 内。

    只靠 pymycobot 的 ±281.45 立方体限位是不够的——立方体角上的点
    距离肩关节能到 400+ mm，实际够不到，固件那边也会失败。
    """
    for name, p in pts.items():
        d = float(np.linalg.norm(np.asarray(p, float) - SHOULDER_MM))
        if d > REACH_MM:
            sys.exit(f"  ✗ {name} {np.round(p, 1).tolist()} mm 距离肩关节 "
                     f"{d:.0f} mm，超过臂长 {REACH_MM:.0f} mm —— 够不到")
        if d < REACH_MIN_MM:
            sys.exit(f"  ✗ {name} {np.round(p, 1).tolist()} mm 距离肩关节只有 "
                     f"{d:.0f} mm，太近了（<{REACH_MIN_MM:.0f} mm）")


def validate(cfg, point, args):
    """纯计算：限位 + 可达性 + 环境安全盒。**不打开串口、不碰硬件。**

    必须在打开串口之前调用（见 main），否则越界参数会先去占串口。
    """
    pre = point + np.array([0.0, args.pre_dy, 0.0])
    post = point + np.array([0.0, args.post_dy, 0.0])
    targets = {"击球点": point, "预挥点": pre, "挥击终点": post}
    lo, hi = check_limits(cfg, targets)
    check_reach(targets)
    from hal.safety import WorkspaceNotConfigured, check_workspace
    try:
        wlo, whi = check_workspace(cfg, targets)
    except WorkspaceNotConfigured as e:
        print()
        print(f"  ✗ {e}")
        print()
        print("  （这条检查在打开串口之前执行，机械臂没有被碰过。）")
        sys.exit(2)
    except ValueError as e:
        print()
        print(f"  ✗ {e}")
        print()
        print("  （越界在打开串口之前就被拒绝，机械臂没有被碰过。）")
        sys.exit(2)
    return pre, post, lo, hi, wlo, whi


def run(mc, cfg, point, args, plan):
    pre, post, lo, hi, wlo, whi = plan
    print("=" * 70)
    print("开环击球 Demo"
          + ("（只摆位）" if args.place else ("（空挥，不摆球）" if args.dry_run else "")))
    print("=" * 70)
    d_shoulder = {
        "击球点": float(np.linalg.norm(point - SHOULDER_MM)),
        "预挥点": float(np.linalg.norm(pre - SHOULDER_MM)),
        "挥击终点": float(np.linalg.norm(post - SHOULDER_MM)),
    }

    precheck(mc)

    start6 = show(mc, "当前末端")
    if start6 is None:
        return 1
    orient = start6[3:]        # 朝向沿用当前姿态

    # 起点也必须在安全盒内：send_coords 走直线，起点在盒外的话中途会扫过盒外。
    # （盒子是凸的，所以两端都在盒内 ⇒ 整条线段都在盒内。）
    from hal.safety import check_workspace
    try:
        check_workspace(cfg, {"当前末端": np.asarray(start6[:3], float)})
        print("  当前位置在安全盒内 ✓（线性移动的整条路径也就在盒内）")
    except ValueError as e:
        print()
        print(f"  ✗ 当前末端不在安全盒内，直线移动可能扫过盒外区域：")
        print(f"     {e}")
        print("  请断电后用手把它挪进安全盒，再重试。这次不会移动。")
        return 3

    print(f"\n  参考点（末端会停到这里）: {np.round(point, 1).tolist()} mm")
    print(f"    距肩关节 {d_shoulder['击球点']:.0f} mm"
          f"（预挥 {d_shoulder['预挥点']:.0f}，终点 {d_shoulder['挥击终点']:.0f}；"
          f"臂长 {REACH_MM:.0f} mm）")
    print(f"  关节/坐标限位            : {np.round(lo, 1).tolist()} ~ "
          f"{np.round(hi, 1).tolist()}")
    print(f"  环境安全盒（你标定的）    : {np.round(wlo, 1).tolist()} ~ "
          f"{np.round(whi, 1).tolist()}")
    print(f"  朝向（沿用当前）          : {np.round(orient, 1).tolist()}")

    # ---------------- 任何运动之前都要求人工确认 ----------------
    # 这一道是硬要求：无论 --place 还是 --dry-run，没有人在终端点头就不许动。
    # （2026.11.22 事故：--dry-run 没有确认环节，被非交互调用后直接让机械臂动了起来）
    print()
    print("  ⚠ 接下来机械臂会移动。请确认：")
    print("     · 周围净空、目标路径上没有墙/桌子/人")
    print("     · 手在电源开关旁")
    if args.yes:
        print("  —— 已用 --yes 跳过人工确认（调用者声明已获授权）")
    elif _ask("  确认移动？输入 MOVE ：") != "MOVE":
        print("  已取消，未移动。")
        return 0

    # ---------------- ① 末端移到参考点 ----------------
    print("\n  ① 末端慢慢移到参考点……")
    try:
        mc.send_coords(with_orientation(point, orient), args.approach_speed, 1)
    except Exception as e:                      # noqa: BLE001
        sys.exit(f"  ✗ 移动被拒绝：{type(e).__name__}: {e}")
    settle(mc)
    show(mc, "末端已停在")

    if args.place:
        print("\n  摆位完成（不会挥击）。")
        print(PLACE_HELP)
        return 0

    # ---------------- ② 摆球（空挥模式跳过） ----------------
    if args.dry_run:
        print("\n  ② 空挥模式：不摆球，直接挥一次并记录轨迹……")
    else:
        print(PLACE_HELP)
        _ask("  球摆好后按回车 → ")

    # ---------------- ③ 退到预挥位置 ----------------
    print("\n  ③ 慢速退到预挥位置……")
    mc.send_coords(with_orientation(pre, orient), args.approach_speed, 1)
    settle(mc)
    show(mc, "预挥位置")
    print(f"     （相对参考点沿 +y 退了 {args.pre_dy:.0f} mm）")

    # ---------------- ④ 倒数 ----------------
    print(f"\n  ④ 准备挥击：从预挥位置横扫过参考点，到 "
          f"{np.round(post, 1).tolist()} mm")
    print(f"     挥击速度 {args.swing_speed}（越大越快）")
    countdown(3, "挥击")

    # ---------------- ⑤ 挥击（同时后台记录轨迹） ----------------
    print("  ⑤ 挥击！（同时记录实际轨迹）")
    def _swing():
        mc.send_coords(with_orientation(post, orient), args.swing_speed, 1)

    ts, ps, swing_time, dropped = record_path_threaded(mc, _swing)
    after = show(mc, "挥击后末端")
    stats = analyze_path(ts, ps, point)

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
    if stats:
        print(f"  轨迹采样 {stats['samples']} 点，平均间隔 "
              f"{stats['dt_mean_ms']:.1f} ms（最快 {stats['dt_min_ms']:.1f} ms）"
              f" → 相当于视觉最多 {1000 / max(stats['dt_mean_ms'], 1e-6):.0f} Hz")
        print(f"  挥击耗时 {swing_time:.2f} s，轨迹长 {stats['path_len']:.1f} mm，"
              f"末端峰值速度 {stats['speed_max'] / 1000:.3f} m/s")
        print()
        print(f"  ★ 轨迹离参考点最近 {stats['min_dist']:.1f} mm")
        err = stats.get("closest_err_xyz")
        if err is not None:
            print(f"    最近时末端在 {np.round(stats['closest_xyz'], 1).tolist()}，"
                  f"参考点 {np.round(stats['closest_target'], 1).tolist()}")
            print(f"    偏差分轴：dx={err[0]:+.1f}  dy={err[1]:+.1f}  dz={err[2]:+.1f} mm")
        print(f"    经过参考点附近时速度 {stats['speed_near'] / 1000:.3f} m/s"
              f"（球在空中时这个速度决定被打出多远）")
        print(f"    结束时离开参考点 {stats['end_err']:.1f} mm"
              f"（应约等于 pre/post 偏移量）")
        print()
        if stats.get("undersampled"):
            print(f"  ⚠ 采样不足（相邻采样点最大间隔 {stats['max_gap']:.0f} mm）：")
            print(f"    运动过程中固件不回 get_coords，所以中间段没采到。")
            print(f"    这时「离参考点最近 {stats['min_dist']:.0f} mm」是采样伪影，"
                  f"不能据此判断路径偏了；")
            print(f"    只有「终点到位误差」是可信的。")
        elif stats["min_dist"] <= 10.0:
            print("  结论：轨迹确实穿过了参考点（≤10 mm）——"
                  "如果那儿有个球，会被板子扫到。")
        else:
            print(f"  结论：轨迹离参考点 {stats['min_dist']:.1f} mm，没穿过去。"
                  f"挥击路径偏了，需要调 --pre-dy / --post-dy。")
    else:
        print(f"  挥击耗时 {swing_time:.2f} s，但轨迹采样失败（只拿到 {len(ts)} 点）。")
        if dropped:
            print("  原因：运动期间串口连续丢应答。可降低 --swing-speed 重试。")
        else:
            print("  可重跑一次；若持续失败，检查串口线/供电。")
    if after is not None:
        d = float(np.linalg.norm(after[:3] - post[:3]))
        print(f"\n  终点到位误差 {d:.1f} mm")

    png = ROOT / "tests" / "swing_path.png"
    if save_plot(ts, ps, pre, point, post, png):
        print(f"  轨迹图已保存 {png}")
    if len(ts):
        csv_path = ROOT / "tests" / "swing_path.csv"
        try:
            np.savetxt(csv_path, np.column_stack([ts, ps]),
                       delimiter=",", header="t_s,x_mm,y_mm,z_mm", comments="")
            print(f"  轨迹原始数据已保存 {csv_path}")
        except Exception:                       # noqa: BLE001
            pass

    print()
    print("  如果真摆了球却没被打到：")
    print("    · 球心高度要和板子同高，别高过板子、也别低到被桌面挡住")
    print("    · 球的横向位置要落在挥击路径上（看上面那个'离目标点最近'）")
    print("    · 只是推了一下 → 加大 --swing-speed（试 40、50）")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
