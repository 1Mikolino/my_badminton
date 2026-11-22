# -*- coding: utf-8 -*-
"""自适应夹爪控制：张开 / 夹紧 / 夹到指定开度。

用途：把纸质/塑料片（当拍子）夹进夹爪里。

用法：
    python tools/gripper.py --status          # 只读：当前开度、是否在动
    python tools/gripper.py --open            # 张开到 100
    python tools/gripper.py --close           # 夹紧（自适应：遇到物体就停）
    python tools/gripper.py --set 35          # 夹到开度 35（细杆/薄片更稳）
    python tools/gripper.py --open --speed 80

夹爪开度含义（这个型号是**自适应夹爪**）：
    100 = 完全张开     0 = 完全闭合
    `--close` 会用舵机的力控模式夹到"刚好夹住物体"，适合夹不规则的片材。
    如果夹得太松/太紧，用 `--set N` 给一个固定开度，或用 `--torque N` 调夹持力。

⚠ 本工具会让夹爪动（不是机械臂动）。夹的时候手指别伸进去。
   任何动作都要在终端里手输确认词；非交互环境会直接退出。
"""

import argparse
import sys
import time
from pathlib import Path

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


def open_arm(cfg):
    try:
        from pymycobot import MyCobot280
    except ImportError:
        sys.exit("需要 pymycobot：pip install pymycobot")
    try:
        return MyCobot280(str(cfg["port"]), str(cfg["baud"]),
                          timeout=float(cfg.get("timeout", 0.5)))
    except Exception as e:              # noqa: BLE001
        sys.exit(f"打不开串口 {cfg['port']}@{cfg['baud']}：{e}")


def read_value(mc):
    v = mc.get_gripper_value()
    return v if isinstance(v, int) and 0 <= v <= 100 else None


def show_status(mc):
    v = read_value(mc)
    mv = mc.is_gripper_moving()
    tq = None
    try:
        tq = mc.is_torque_gripper()
    except Exception:                   # noqa: BLE001
        pass
    if v is None:
        print("  ✗ 读不到夹爪开度（-1 = 没有应答，检查屏幕 USB UART / Atom ok）")
        return None
    print(f"  夹爪开度   : {v} / 100   （100 = 全张，0 = 全闭）")
    print(f"  是否在动   : {mv}")
    if tq is not None:
        note = {40: "力控", 9: "非力控"}.get(tq, "未知（既不是 40 也不是 9）")
        print(f"  力控标识   : {tq}（{note}）")
    return v


def main():
    ap = argparse.ArgumentParser(description="自适应夹爪控制")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--status", action="store_true", help="只读状态")
    g.add_argument("--open", action="store_true", help="张开到 100")
    g.add_argument("--close", action="store_true", help="夹紧（自适应，遇物即停）")
    g.add_argument("--set", type=int, default=None, metavar="N",
                   help="夹到指定开度 0~100")
    ap.add_argument("--speed", type=int, default=40, help="速度 0~100（默认 40）")
    ap.add_argument("--torque", type=int, default=None,
                    help="夹持力 150~980（可选，HTS 夹爪才有效）")
    args = ap.parse_args()

    if args.set is not None and not (0 <= args.set <= 100):
        sys.exit(f"--set 必须在 0~100，收到 {args.set}")
    if args.torque is not None and not (150 <= args.torque <= 980):
        sys.exit(f"--torque 必须在 150~980，收到 {args.torque}")

    cfg = load_yaml(ROOT / "config" / "hardware.yaml")
    mc = open_arm(cfg)
    try:
        print("=" * 66)
        print("自适应夹爪")
        print("=" * 66)
        v0 = show_status(mc)
        if v0 is None:
            return 1
        if args.status:
            return 0

        if args.open:
            what, word = f"张开夹爪（当前 {v0} → 100）", "OPEN"
        elif args.close:
            what, word = f"夹紧夹爪（当前 {v0} → 自适应夹到物体）", "CLOSE"
        else:
            what, word = f"把夹爪开度设成 {args.set}（当前 {v0}）", "SET"

        print()
        print(f"  动作: {what}，速度 {args.speed}"
              + (f"，夹持力 {args.torque}" if args.torque else ""))
        print("  ⚠ 手指别伸进夹爪里。")
        if _ask(f"  确认？输入 {word} ：") != word:
            return 0

        if args.torque is not None:
            try:
                r = mc.set_HTS_gripper_torque(args.torque)
                print(f"  夹持力设置返回: {r!r}")
            except Exception as e:      # noqa: BLE001
                print(f"  ⚠ 夹持力设置失败（可能不是 HTS 夹爪）：{type(e).__name__}: {e}")

        try:
            if args.open:
                mc.set_gripper_value(100, args.speed, 1)
            elif args.close:
                mc.set_gripper_state(1, args.speed)
            else:
                mc.set_gripper_value(args.set, args.speed, 1)
        except Exception as e:          # noqa: BLE001
            sys.exit(f"  夹爪指令被拒绝：{type(e).__name__}: {e}")

        # 等夹爪动完
        t0 = time.time()
        while time.time() - t0 < 6.0:
            time.sleep(0.3)
            try:
                if not mc.is_gripper_moving():
                    break
            except Exception:           # noqa: BLE001
                break

        print()
        v1 = show_status(mc)
        if v1 is not None and args.close:
            print()
            print(f"  夹住后的开度 = {v1}（这个数就是被夹物体的厚度对应的位置）")
            print(f"  建议：轻轻拉一下板子确认夹紧；太松就 --set {max(0, v1 - 8)}，"
                  f"太紧就 --torque 300 再 --close")
        return 0
    finally:
        mc.close()


if __name__ == "__main__":
    sys.exit(main())
