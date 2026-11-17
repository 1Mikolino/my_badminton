# -*- coding: utf-8 -*-
"""运动闭环测试：让机械臂做**小幅、分段、可中止**的动作，测出"指令 vs 实际"的误差。

这是所有后续工作的地基：这个数字决定了后面规划的精度指标能不能达标。
    ≤0.5°  → 在 0.28 m 臂展上约 2.4 mm，可以直接做击球规划
    ~2°    → 约 10 mm，还行
    ≥5°    → 约 24 mm，必须先查标定/机械间隙，规划再好也没用

做法（净位移为零，全程最后回到起始姿态）：
    对每个关节：记起始角 → 发「起始 + delta」→ 等停 → 读实际 → 记误差
                → 发回起始角 → 等停 → 记回位误差
    全部做完再比一次末端坐标，检查有没有累积漂移。

用法：
    python tools/motion_test.py                  # 默认：6 个关节各 +5°，速度 10
    python tools/motion_test.py --delta 3 --speed 8
    python tools/motion_test.py --joints 1,2,3   # 只测前三个（位置链）

⚠ 会让机械臂动。跑之前：清空周围、手放在电源开关旁。每次都会先倒计时 5 秒，Ctrl+C 可中止。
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

# 关节安全步长上限：再大就不是"小动作"了，不允许
MAX_DELTA_DEG = 10.0
SETTLE_TOL_DEG = 0.30
SETTLE_TIMEOUT = 8.0


def _ask(prompt):
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        sys.exit("非交互环境或已中断：没有做任何操作。")


def _ok(v, n=6):
    return isinstance(v, (list, tuple)) and len(v) >= n


def read_angles(mc):
    a = mc.get_angles()
    return np.asarray(a, float) if _ok(a) else None


def read_coords(mc):
    c = mc.get_coords()
    return np.asarray(c, float) if _ok(c) else None


def show(mc, label):
    a, c = read_angles(mc), read_coords(mc)
    if a is None:
        print(f"  ✗ {label}: 读不到角度（-1 = 没有应答，检查屏幕 USB UART / Atom ok）")
        return None, None
    print(f"  {label}")
    print(f"    角度: {np.round(a, 2).tolist()}")
    if c is not None:
        print(f"    坐标: {np.round(c[:3], 1).tolist()} mm")
    return a, c


def settle(mc, joint, target_deg, timeout=SETTLE_TIMEOUT):
    """等某个关节走到 target（或超时），返回最终角度数组。"""
    t0 = time.time()
    while time.time() - t0 < timeout:
        time.sleep(0.2)
        a = read_angles(mc)
        if a is None:
            return None
        if abs(a[joint - 1] - target_deg) <= SETTLE_TOL_DEG:
            return a
    return read_angles(mc)


def main():
    ap = argparse.ArgumentParser(description="运动闭环测试（小幅、净位移为零）")
    ap.add_argument("--joints", type=str, default="1,2,3,4,5,6",
                    help="要测的关节，如 1,2,3（默认全部）")
    ap.add_argument("--delta", type=float, default=5.0, help="步长（度），默认 5，上限 10")
    ap.add_argument("--speed", type=int, default=10, help="速度 1~100，默认 10（慢）")
    args = ap.parse_args()

    try:
        joints = [int(x) for x in args.joints.replace(" ", "").split(",") if x]
    except ValueError:
        sys.exit(f"--joints 格式不对：{args.joints!r}")
    if not joints or any(j < 1 or j > 6 for j in joints):
        sys.exit(f"--joints 只能是 1~6：{joints}")
    if not (0 < args.delta <= MAX_DELTA_DEG):
        sys.exit(f"--delta 必须在 (0, {MAX_DELTA_DEG}] 度之间，收到 {args.delta}")
    if not (1 <= args.speed <= 100):
        sys.exit(f"--speed 必须在 1~100，收到 {args.speed}")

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
        return run(mc, joints, args.delta, args.speed)
    except KeyboardInterrupt:
        print("\n\n  已中断（Ctrl+C）。机械臂停在当前位置，没有继续动作。")
        show(mc, "当前")
        return 130
    finally:
        mc.close()


def run(mc, joints, delta, speed):
    print("=" * 70)
    print("运动闭环测试  ——  小幅、净位移为零")
    print("=" * 70)

    # ---------------- 预检 ----------------
    power = mc.is_power_on()
    free = mc.is_free_mode()
    print(f"  上电 = {power}，自由模式 = {free}")
    if power not in (0, 1):
        sys.exit("  机械臂没有应答（-1）。请先在屏幕上选 USB UART 并按 OK、等 Atom ok。")
    if power != 1:
        sys.exit("  舵机未使能。先在屏幕上选 USB UART / 按 OK / 等 Atom ok。")
    if free != 0:
        sys.exit("  现在是自由模式，姿态不稳定，测试没意义。先跑 calibrate_real.py --lock。")

    start, start_c = show(mc, "起始姿态")
    if start is None:
        return 1

    moves = []
    for j in joints:
        tgt = start[j - 1] + delta
        moves.append((j, tgt, start[j - 1]))

    print()
    print(f"  将要做的动作（速度 {speed}，每次 +{delta}° 后立刻回原位）：")
    for j, tgt, _ in moves:
        print(f"    J{j}: {start[j - 1]:+.2f}° → {tgt:+.2f}° → 回到 {start[j - 1]:+.2f}°")
    print(f"  预计末端移动量约 {np.radians(delta) * 282:.0f} mm/次（0.28 m 臂展）")

    print()
    print("  ⚠ 请确认：周围清空、手放在电源开关旁、没有人扶着机械臂。")
    got = _ask("  确认开始？输入 MOVE ：")
    if got != "MOVE":
        return 0

    print("\n  5 秒后开始…… (Ctrl+C 可中止)")
    for i in range(5, 0, -1):
        print(f"  {i}", end="", flush=True)
        time.sleep(1.0)
    print()

    # ---------------- 逐关节 ----------------
    rows = []
    for j, tgt, home in moves:
        mc.send_angle(j, tgt, speed)
        a = settle(mc, j, tgt)
        if a is None:
            print(f"  ✗ J{j} 过程中读不到角度，停止后续测试。")
            break
        err = float(a[j - 1] - tgt)

        mc.send_angle(j, home, speed)
        b = settle(mc, j, home)
        back = float(b[j - 1] - home) if b is not None else float("nan")

        rows.append((j, home, tgt, float(a[j - 1]), err, back))
        print(f"  J{j}: 起始 {home:+.2f} → 目标 {tgt:+.2f} → 实测 {a[j - 1]:+.2f}"
              f"   误差 {err:+.3f}°   回位误差 {back:+.3f}°")

        if abs(back) > 2.0:
            print(f"  ⚠ J{j} 回位误差超过 2°，停止后续测试（可能有间隙或阻力异常）。")
            break

    # ---------------- 收尾：回到起始姿态 ----------------
    time.sleep(0.5)
    end, end_c = show(mc, "结束姿态")
    if end is None:
        return 1

    # ---------------- 报告 ----------------
    print()
    print("=" * 70)
    print("结果")
    print("=" * 70)
    if not rows:
        print("  没有完成任何一次动作，没有数据。")
        return 1

    print(f"  {'关节':<5}{'起始':>9}{'目标':>9}{'实测':>9}{'误差(°)':>10}{'回位(°)':>10}")
    for j, home, tgt, act, err, back in rows:
        print(f"  J{j:<4}{home:9.2f}{tgt:9.2f}{act:9.2f}{err:10.3f}{back:10.3f}")

    errs = np.abs([r[4] for r in rows])
    backs = np.abs([r[5] for r in rows])
    max_err = float(errs.max())
    print()
    print(f"  最大跟踪误差 {max_err:.3f}°    最大回位误差 {float(backs.max()):.3f}°")
    print(f"  换算到 0.28 m 臂展 ≈ {np.radians(max_err) * 282:.2f} mm")

    if start_c is not None and end_c is not None:
        home_err = float(np.abs(start - end).max())
        dpos = float(np.linalg.norm(end_c[:3] - start_c[:3]))
        print(f"  整体回位：角度最大差 {home_err:.3f}°，末端位置差 {dpos:.2f} mm")

    print()
    if max_err <= 0.5:
        print("  结论：跟踪误差 ≤0.5°，约 2.4 mm —— 精度够，可以直接做击球规划。")
    elif max_err <= 2.0:
        print("  结论：跟踪误差 ≤2°，约 10 mm —— 可用，规划时留 2 cm 余量。")
    else:
        print("  结论：跟踪误差 >2° —— 先别做规划。要查：标定精度、舵机间隙、是否有阻力。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
