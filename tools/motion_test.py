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


def settle_coords(mc, timeout=SETTLE_TIMEOUT):
    """等末端坐标稳定下来（连续两次读数几乎不变）。"""
    t0 = time.time()
    prev = read_coords(mc)
    while time.time() - t0 < timeout:
        time.sleep(0.25)
        cur = read_coords(mc)
        if cur is None:
            return None
        if prev is not None and np.linalg.norm(cur[:3] - prev[:3]) < 0.3:
            return cur
        prev = cur
    return prev


def run_coords_test(mc, dz, speed):
    """测固件支不支持 send_coords（笛卡尔指令）。

    这决定了真机后端的架构：
      支持  → 算法层"球拍去哪个世界坐标"可以直接下发，不用自己写 6 轴逆解；
      不支持 → 必须自研正逆解。
    """
    print("=" * 70)
    print("笛卡尔指令测试（send_coords）")
    print("=" * 70)
    power, free = mc.is_power_on(), mc.is_free_mode()
    print(f"  上电 = {power}，自由模式 = {free}")
    if power not in (0, 1):
        sys.exit("  机械臂没有应答（-1）。请先在屏幕上选 USB UART 并按 OK、等 Atom ok。")
    if power != 1 or free != 0:
        sys.exit("  需要：已上电（power=1）且不在自由模式（free=0）。")

    a0, c0 = show(mc, "起始姿态")
    if a0 is None or c0 is None:
        return 1

    target = c0.copy()
    target[2] += dz
    print()
    print(f"  动作：末端沿 z 方向移动 {dz:+.1f} mm（往下 = 负值，从最大伸展量往里收，不会超程）")
    print(f"        {np.round(c0[:3], 1).tolist()}  →  {np.round(target[:3], 1).tolist()}")
    print(f"  速度 {speed}（慢），姿态朝向保持不变")
    got = _ask("\n  确认开始？输入 MOVE ：")
    if got != "MOVE":
        return 0

    print("\n  5 秒后开始…… (Ctrl+C 可中止)")
    for i in range(5, 0, -1):
        print(f"  {i}", end="", flush=True)
        time.sleep(1.0)
    print()

    ret = mc.send_coords(target.tolist(), speed, 1)      # mode 1 = 直线插值
    print(f"  send_coords 返回: {ret!r}")
    c1 = settle_coords(mc)
    time.sleep(0.3)
    c1 = read_coords(mc)
    a1 = read_angles(mc)
    if c1 is None or a1 is None:
        print("  ✗ 移动后读不到数据，停止。")
        return 1

    moved = float(np.linalg.norm(c1[:3] - c0[:3]))
    err = float(np.linalg.norm(c1[:3] - target[:3]))
    da = float(np.abs(a1 - a0).max())
    print()
    print(f"  实测末端位移 {moved:.2f} mm（目标 {abs(dz):.1f} mm），到位误差 {err:.2f} mm")
    print(f"  关节最大变化 {da:.2f}°")

    # 回原位：**用关节角回位，不再发一次笛卡尔坐标**。
    # 原因（实测）：本机零位 z = 413.3 mm，而 pymycobot 的 coord 上限是 412.67 mm，
    # 直接 send_coords(起始坐标) 会被客户端校验拦下，人就停在新位置了。
    print("\n  回到起始姿态（用关节角回位，绕开坐标上限）……")
    back_ok = True
    try:
        mc.send_angles(a0.tolist(), speed)
        t0 = time.time()
        while time.time() - t0 < SETTLE_TIMEOUT:
            time.sleep(0.25)
            a2 = read_angles(mc)
            if a2 is not None and float(np.abs(a2 - a0).max()) <= 0.5:
                break
    except Exception as e:                                # noqa: BLE001
        back_ok = False
        print(f"  ⚠ 回位失败：{type(e).__name__}: {e}")
    finally:
        a3, c3 = show(mc, "结束姿态")
        if a3 is not None:
            d = float(np.abs(a3 - a0).max())
            print(f"  与起始姿态的关节差 {d:.2f}°" + ("" if back_ok else "  ⚠ 未回到原位"))

    print()
    print("=" * 70)
    if moved >= abs(dz) * 0.5:
        print(f"  ✅ send_coords 有效：末端真的动了 {moved:.1f} mm（到位误差 {err:.1f} mm）")
        print(f"     → 真机可以直接接受笛卡尔目标，**不需要自己写 6 轴逆解**。")
    else:
        print(f"  ❌ send_coords 没生效：末端只动了 {moved:.2f} mm（≈ 没动）。")
        print(f"     → 固件的笛卡尔指令走不通，真机后端必须自研 6 轴正逆解。")
    print("=" * 70)
    return 0


def run_pose(mc, spec, speed):
    """直接把关节角发到指定值（用于把机械臂摆回某个已知姿态）。"""
    try:
        angles = [float(x) for x in spec.replace(" ", "").split(",")]
    except ValueError:
        sys.exit(f"--pose 格式不对：{spec!r}，应形如 2.46,-1.31,-0.96,-1.66,108.45,97.29")
    if len(angles) != 6:
        sys.exit(f"--pose 需要 6 个角度，收到 {len(angles)} 个")

    from pymycobot.error import RobotLimit
    lim = RobotLimit().robot_limit["MyCobot280"]
    lo = np.asarray(lim["angles_min"], float)
    hi = np.asarray(lim["angles_max"], float)
    tgt = np.asarray(angles, float)
    if np.any(tgt < lo) or np.any(tgt > hi):
        sys.exit(f"目标超出关节限位：\n  目标 {np.round(tgt, 1).tolist()}\n"
                 f"  允许 {lo.tolist()} ~ {hi.tolist()}")

    print("=" * 70)
    print("摆到指定关节角")
    print("=" * 70)
    power, free = mc.is_power_on(), mc.is_free_mode()
    print(f"  上电 = {power}，自由模式 = {free}")
    if power not in (0, 1):
        sys.exit("  机械臂没有应答（-1）。请先在屏幕上选 USB UART 并按 OK、等 Atom ok。")
    if power != 1 or free != 0:
        sys.exit("  需要：已上电（power=1）且不在自由模式（free=0）。")

    a0, _ = show(mc, "当前姿态")
    if a0 is None:
        return 1
    print(f"\n  目标角度: {np.round(tgt, 2).tolist()}")
    print(f"  变化量  : {np.round(tgt - a0, 2).tolist()}"
          f"  （最大 {np.abs(tgt - a0).max():.1f}°）")
    if _ask("\n  确认执行？输入 POSE ：") != "POSE":
        return 0

    mc.send_angles(tgt.tolist(), speed)
    t0 = time.time()
    while time.time() - t0 < 20.0:
        time.sleep(0.3)
        a1 = read_angles(mc)
        if a1 is not None and float(np.abs(a1 - tgt).max()) <= 0.5:
            break
    a2, _ = show(mc, "结束姿态")
    if a2 is not None:
        print(f"  与目标的关节差 {float(np.abs(a2 - tgt).max()):.2f}°")
    return 0


def main():
    ap = argparse.ArgumentParser(description="运动闭环测试（小幅、净位移为零）")
    ap.add_argument("--joints", type=str, default="1,2,3,4,5,6",
                    help="要测的关节，如 1,2,3（默认全部）")
    ap.add_argument("--delta", type=float, default=5.0, help="步长（度），默认 5，上限 10")
    ap.add_argument("--speed", type=int, default=10, help="速度 1~100，默认 10（慢）")
    ap.add_argument("--coords", action="store_true",
                    help="改测笛卡尔指令 send_coords（末端走 dz 毫米），不动关节")
    ap.add_argument("--dz", type=float, default=-10.0,
                    help="--coords 时末端沿 z 的位移 mm，默认 -10（往下，安全）")
    ap.add_argument("--pose", type=str, default=None,
                    help="直接把关节角发到指定值，如 2.46,-1.31,-0.96,-1.66,108.45,97.29")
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
        if args.pose:
            return run_pose(mc, args.pose, args.speed)
        if args.coords:
            return run_coords_test(mc, args.dz, args.speed)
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
