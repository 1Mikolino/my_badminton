# -*- coding: utf-8 -*-
"""myCobot 280 零位校准工具。

为什么直接操作 pymycobot、不走 RealBackend 的运动闸门：
    校准是打开闸门的**前置条件**，闸门不该管维修操作。
    所以本工具用**必须手输的确认词**当安全措施，而不是 allow_motion。

用法（每条都需要你在终端里手输确认词）：

    python tools/calibrate_real.py --status      # 只读：看当前角度/编码器/上电/夹爪
    python tools/calibrate_real.py --unlock      # 进自由模式，之后可以用手掰动
    python tools/calibrate_real.py --lock        # 退出自由模式并锁住（停在当前姿态）
    python tools/calibrate_real.py --save-zero   # 把当前锁住的姿态记为 0°（不移动，最安全）
    python tools/calibrate_real.py --zero-test   # 慢速回到全 0，用来判断"到底校没校过"
    python tools/calibrate_real.py --write       # 松闸 → 你手摆零位 → 写零点（写舵机 EEPROM）

推荐流程（断电摆、上电记账，机械臂完全不用被指令驱动）：
    1) 托住手臂 → 关电源 → 用手把 6 个关节摆到机械零位（竖直直线）
    2) 保持不动 → 开电源（它在原地锁住，不会自己动）
    3) python tools/calibrate_real.py --status      看角度
    4) python tools/calibrate_real.py --save-zero   记成 0°
    5) python tests/check_real.py                   复核

上电状态下舵机是**力矩锁定**的，用手掰不动，硬掰只会堵转（刺耳声）并磨损齿轮。
要用手摆姿态，必须先 `--unlock` 进自由模式；`--lock` 会把姿态锁在当前位置。
（也可以直接断电，但断电后编码器读不到，没法用来做校准 —— 校准必须在锁住的瞬间读编码器。）

先跑 --zero-test：
    如果机械臂跑到全 0 之后是**一条竖直直线**（描述见下），说明它本来就是校准好的，
    不需要 --write。如果姿态是歪的/折的，才需要 --write。

--write 做的事（对应官方校准流程）：
    power_on → set_free_mode(1)（自由模式，可手掰）
      ← 你用手把 6 个关节摆到机械零位
    set_free_mode(0) → focus_all_servos（锁住并在当前姿态保持）
    set_servo_calibration(1..6) → power_off/on
    set_servo_calibration 的固件语义是「把该关节当前编码器值当作 0°」（pymycobot 原文档
    原文：*The current position of the calibration joint actuator is the angle zero point*），
    写入后掉电仍然有效。

⚠ 本工具会让机械臂运动 / 进自由模式 / 写舵机 EEPROM。跑之前：清空周围、手放在电源开关旁。
   进自由模式的瞬间机械臂会**变软**（像断电一样往下掉），必须先用一只手托住。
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

ZERO_POSE_HELP = """
机械零位怎么找（myCobot 280）：
  每个关节两端各有一个**半圆标记**，两个半圆对齐 = 该关节 0°。
  这是机械零位的定义，比"摆成竖直"可靠得多 —— 所以手臂可以**横躺在桌面上**摆，
  不必竖起来，也就不会出现重心偏出底座、整机翻倒的问题。

  J1 / J2 / J3 ：必须对齐。这三个决定末端**位置**，误差会直接变成定位误差。
  J4 / J5 / J6 ：能对齐最好（决定夹爪/球拍朝向）。装了夹爪后如果某一节别住了、
                 半圆被挡住看不见，**可以跳过**：位置精度不受影响，只是朝向基准差一点。

断电后每个关节都是软的，可以一节一节摆；摆的过程中会滑动，可以用橡皮筋或胶带
临时把该节缠住防滑。全部对好后保持不动，再上电（会在原地锁住）。"""


# ======================================================================
def open_arm(cfg):
    try:
        from pymycobot import MyCobot280
    except ImportError:
        sys.exit("需要 pymycobot：pip install pymycobot")
    try:
        return MyCobot280(str(cfg["port"]), str(cfg["baud"]),
                          timeout=float(cfg.get("timeout", 0.5)))
    except Exception as e:            # noqa: BLE001
        sys.exit(f"打不开串口 {cfg['port']}@{cfg['baud']}：{e}\n"
                 f"  检查：线插好没、是否被 MyStudio/别的脚本占用、机械臂是否上电。")


def _looks_ok(v, n=6):
    """pymycobot 拿不到应答时返回 -1（或 None），这里统一判一下。"""
    return isinstance(v, (list, tuple)) and len(v) >= n


def read_state(mc, label=""):
    angles = mc.get_angles()
    encs = mc.get_encoders()
    if not (_looks_ok(angles) and _looks_ok(encs)):
        print(f"  ✗ 读不到数据（get_angles={angles!r}, get_encoders={encs!r}）")
        print("    返回 -1 就是「没有应答」。最常见的原因，按顺序排查：")
        print("      1) M5Stack 屏幕上是否选中了 USB UART 并按了 OK？")
        print("      2) 屏幕上 Atom 是否显示 ok？（不是 ok 说明 Basic 和 Atom 没通）")
        print("      3) 串口是否被别的程序占着（MyStudio / 另开的终端）？")
        print("      4) USB 线是否插在底座那个口（不是 Atom 上那个）？")
        return None, None
    if label:
        print(f"  {label}")
    print(f"    {'关节':<5}{'角度(°)':>10}{'编码器':>9}")
    for i in range(6):
        print(f"     J{i + 1:<4}{angles[i]:10.2f}{encs[i]:9.0f}")
    return np.asarray(angles, float), np.asarray(encs, float)


def wait_until_still(mc, timeout=25.0, tol=0.6):
    """等机械臂停下来（连续两次读数几乎不变）。"""
    t0 = time.time()
    prev = mc.get_angles()
    while time.time() - t0 < timeout:
        time.sleep(0.25)
        cur = mc.get_angles()
        if cur is None or prev is None:
            continue
        if np.max(np.abs(np.asarray(cur) - np.asarray(prev))) < tol:
            return np.asarray(cur, float)
        prev = cur
    return None


def _ask(prompt):
    """读一行输入。**非交互环境（stdin 关闭/EOF）直接退出，绝不继续。**

    这道保险的作用：任何自动化脚本、CI、或者误在后台跑的时候，
    工具宁可报错退出，也不可能真的去松闸/写零点。
    """
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        sys.exit("非交互环境或已中断：没有做任何操作。")


def confirm(prompt, word):
    print()
    print(prompt)
    got = _ask(f"确认请输入 {word} （直接回车取消）：")
    if got != word:
        sys.exit("已取消，未做任何操作。")
    return True


def do_unlock(mc):
    """进自由模式：舵机松力矩，机械臂变得可以手掰。"""
    mc.power_on()
    mc.set_free_mode(1)
    time.sleep(1.2)


def do_lock(mc):
    """退出自由模式并锁住：停在当前姿态保持。"""
    mc.set_free_mode(0)
    mc.focus_all_servos()
    time.sleep(1.2)


def cmd_unlock(mc, cfg):
    print("=" * 70)
    print("进自由模式（之后可以用手掰动机械臂）")
    print("=" * 70)
    print(f"  当前 自由模式 = {mc.is_free_mode()}（0 = 锁死，所以现在掰不动）")
    confirm("""⚠ 这一步的瞬间机械臂会**变软**，像断电一样往下掉。
  · 请先用一只手托住机械臂（尤其是现在 z≈15 mm、贴着桌面的姿态）；
  · 另一只手准备随时断电；
  · 松手之后它就是软的，你可以随便掰到想要的姿态。""", "UNLOCK")

    do_unlock(mc)
    free = mc.is_free_mode()
    print(f"\n  自由模式 = {free}（1 = 已松，可以手掰）")
    read_state(mc, "松闸后（角度/编码器仍可读，所以能边掰边看）")
    print()
    print("  现在用手把它摆到目标姿态，摆好后跑：")
    print("      python tools\\calibrate_real.py --lock")
    print("  或直接跑 --write 完成整条校准流程。")


def cmd_lock(mc, cfg):
    print("=" * 70)
    print("退出自由模式并锁住")
    print("=" * 70)
    confirm("""机械臂会在**当前姿态**被锁住并保持。
  · 确认手已经离开、周围没有障碍；
  · 锁住后它就掰不动了（这是正常的）。""", "LOCK")

    do_lock(mc)
    print(f"\n  自由模式 = {mc.is_free_mode()}（0 = 已锁定）")
    read_state(mc, "锁定后的姿态")
    print("\n  下一步：")
    print("      已校准好 → 继续做 IK")
    print("      想写零点 → python tools\\calibrate_real.py --write")


def cmd_save_zero(mc, cfg, joints=(1, 2, 3, 4, 5, 6)):
    """把【当前锁住的姿态】记为各关节 0°（不松闸、不移动）。

    这是给"断电用手摆好 → 上电原地锁住 → 记账"这条流程用的：
    整个过程机械臂不需要被指令驱动，最安全。

    joints 可以只给一部分：例如只写 J5/J6，避免覆盖 J1–J4 已有的正确校准。
    """
    joints = tuple(sorted(set(int(j) for j in joints)))
    print("=" * 70)
    print("把当前姿态记为 0°（写舵机 EEPROM，不移动机械臂）")
    print("=" * 70)
    print(f"  本次只写这些关节：{['J%d' % j for j in joints]}")

    free = mc.is_free_mode()
    if free == 1:
        sys.exit("当前是自由模式（is_free_mode=1），姿态不稳定，不能记账。\n"
                 "  先跑 --lock 把姿态锁住，再回来跑 --save-zero。")

    print(f"  上电 = {mc.is_power_on()}，自由模式 = {free}（0 = 已锁住，可以记账）")
    angles, encs = read_state(mc, "当前姿态 —— 这组角度即将被记为全 0")
    if angles is None:
        sys.exit("读不到角度，先检查连接。")

    # 关键提示：如果被写的关节读数已经接近 0，写进去只是把手工误差固化，
    # 通常说明这台本来就已经校准过（标记与固件零点一致），不该覆盖。
    near_zero = [j for j in joints if abs(angles[j - 1]) <= 5.0]
    far = [j for j in joints if abs(angles[j - 1]) > 5.0]
    print()
    if near_zero:
        print(f"  ⚠ J{', J'.join(str(j) for j in near_zero)} 已经接近 0"
              f"（≤5°）：写进去只会把手工对准的误差固化。")
        print(f"    如果这台本来校准正确，这些关节**不该重写**。")
    if far:
        print(f"  ℹ J{', J'.join(str(j) for j in far)} 离 0 较远"
              f"（{'/'.join(f'{abs(angles[j - 1]):.1f}°' for j in far)}）：")
        print(f"    只有当你确实把它们对到了半圆标记，才应该在这里记账。")

    print()
    print("  写入后，上面被写关节的角度会变成 0，之后对它们的运动学以这个姿态为基准。")
    confirm("""确认现在机械臂就是机械零位？
  · 被写的关节两端半圆标记已经对齐（这是机械零位的定义）；
  · 如果没对齐，现在按回车取消，先断电摆好再来。""", "SAVE")

    print("\n  写入中……")
    for j in joints:
        try:
            mc.set_servo_calibration(j)
            print(f"    J{j} 已写入")
        except Exception as e:        # noqa: BLE001
            print(f"    J{j} 写入失败：{type(e).__name__}: {e}")
        time.sleep(0.35)

    print("\n  断电重启使其生效……")
    mc.power_off()
    time.sleep(1.5)
    mc.power_on()
    time.sleep(1.0)

    final, _ = read_state(mc, "重启后的读数")
    if final is None:
        print("  ⚠ 重启后读不到数据，请重新插拔 USB 再跑 --status。")
        return
    written = np.array([final[j - 1] for j in joints])
    dev = float(np.abs(written).max())
    print()
    if dev <= 3.0:
        print(f"  ✅ 校准完成：被写关节读数最大偏差 {dev:.2f}°（应为全 ≈ 0）")
        print(f"     接着跑：python tests\\check_real.py 复核")
    else:
        print(f"  ⚠ 写入后仍偏离 0 最大 {dev:.2f}°，可能没写进去。可重跑本命令。")


# ======================================================================
def cmd_status(mc, cfg):
    print("=" * 70)
    print(f"只读状态  {cfg['port']}@{cfg['baud']}")
    print("=" * 70)
    print("  ⚠ 先看一眼 M5Stack 屏幕：USB UART 已选中、Atom 显示 ok，舵机才是真锁住的")
    print(f"      （软件只能读出 is_power_on，判断不了屏幕模式）")
    print(f"  上电: {mc.is_power_on()}")
    print(f"  夹爪: {mc.get_gripper_value()}")
    print(f"  自由模式(free mode): {mc.is_free_mode()}")
    read_state(mc, "当前位姿")


def cmd_zero_test(mc, cfg, speed):
    print("=" * 70)
    print("零位测试：慢速移动到全 0 关节角，用来判断是否已校准")
    print("=" * 70)
    start, _ = read_state(mc, "移动前")
    if start is None:
        return
    confirm(f"""接下来机械臂会分两段以 speed={speed} 慢速移动到关节角全 0：
  第一段只走一半（先让你看方向对不对），确认后再走到底。
  · 请先清空机械臂周围、把手放在电源开关旁；
  · 如果动作方向明显不对（往下压、要撞桌子），立刻断电。

  注意：J2 现在读 {start[1]:.1f}°，走到 0 是 {abs(start[1]):.0f}° 的大动作 —— 所以分两段。""",
            "MOVE")

    mc.power_on()
    mc.focus_all_servos()
    time.sleep(0.3)
    print("\n  5 秒后开始…… (Ctrl+C 可中止)")
    for i in range(5, 0, -1):
        print(f"  {i}", end="", flush=True)
        time.sleep(1.0)
    print()

    # ---- 第一段：走一半 ----
    half = (start * 0.5).tolist()
    print(f"  第一段 → 一半位置 {np.round(half, 1).tolist()}")
    mc.send_angles(half, speed)
    if wait_until_still(mc) is None:
        print("  ⚠ 停不下来，请到现场看一眼。")
        read_state(mc, "当前")
        return
    mid, _ = read_state(mc, "第一段完成")

    # ---- 第二段：走到底 ----
    print()
    print("  看一下刚才的动作：它是往「变直 / 竖起来」的方向走吗？")
    print("  如果是往桌子/机身里压，现在按 Ctrl+C 或直接断电。")
    _ask("  确认继续走到底，按回车……")

    print("  第二段 → 全 0")
    mc.send_angles([0, 0, 0, 0, 0, 0], speed)
    final = wait_until_still(mc)
    print()
    if final is None:
        print("  ⚠ 15 秒内没有停下（可能被卡住或速度太慢），请到现场看一眼。")
        read_state(mc, "当前")
        return
    angles, _ = read_state(mc, "移动后")

    dev = np.abs(angles).max()
    print()
    print("=" * 70)
    if dev <= 2.0:
        print("结论：指令是全 0，实测也是全 0（各关节偏差 < 2°）")
        print("  现在去看机械臂的姿态是不是一条竖直直线：")
        print("    是  → 这台已经校准好，不需要 --write，直接去做 IK。")
        print("    不是 → 编码器 0 点≠机械零位，需要跑 --write 重写零点。")
    else:
        print(f"结论：指令是全 0，但读回偏差最大 {dev:.2f}°，没到目标姿态。")
        print("  可能被限位/障碍挡住，或舵机有问题 —— 先到现场看一眼。")
    print("=" * 70)


def cmd_write(mc, cfg):
    print("=" * 70)
    print("写零点（会修改舵机 EEPROM）")
    print("=" * 70)
    print(ZERO_POSE_HELP)
    confirm("""这一步会：
  1) 让所有舵机松闸（机械臂会变软，必须有手托住）；
  2) 由你把它摆到机械零位；
  3) 把当前编码器值写为各关节的 0°（掉电保留）。
  摆错位置 = 所有角度一起偏，但可以重跑本工具纠正。""", "CALIBRATE")

    mc.power_on()
    mc.focus_all_servos()
    time.sleep(0.5)

    print()
    _ask("  托住机械臂，然后按回车进自由模式（它会立刻变软）……")
    do_unlock(mc)
    print(f"  已进入自由模式（is_free_mode = {mc.is_free_mode()}）。")
    print("  请用手把 6 个关节摆到零位（见上面的说明）。")
    print("  摆的过程中可以随时读一下当前角度参考：")
    read_state(mc, "当前（自由模式）")

    _ask("\n  摆好并保持不动后，按回车锁住舵机……")
    do_lock(mc)
    angles, encs = read_state(mc, "锁住后的读数（此时角度还是旧零点算的，不用管）")

    got = _ask("\n  确认把当前位置写为 0°？输入 WRITE ：")
    if got != "WRITE":
        sys.exit("已取消：没有写入任何东西（舵机已重新锁住）。")

    print("\n  写入中……")
    for j in range(1, 7):
        try:
            mc.set_servo_calibration(j)
            print(f"    J{j} 已写入")
        except Exception as e:        # noqa: BLE001
            print(f"    J{j} 写入失败：{type(e).__name__}: {e}")
        time.sleep(0.35)

    print("\n  断电重启使其生效……")
    mc.power_off()
    time.sleep(1.5)
    mc.power_on()
    time.sleep(1.0)

    final, _ = read_state(mc, "重启后的读数")
    if final is None:
        print("  ⚠ 重启后读不到数据，请重新插拔 USB 再跑 --status。")
        return
    dev = np.abs(final).max()
    print()
    if dev <= 3.0:
        print(f"  ✅ 校准成功：现在六轴读数最大偏差 {dev:.2f}°（应全 ≈ 0）")
        print(f"     接着跑 python tests/check_real.py 做一次回归确认。")
    else:
        print(f"  ⚠ 写入后读数仍偏离 0 最大 {dev:.2f}°，可能没写进去。")
        print(f"     重跑 --write；若一直不行，可能是舵机固件/限位问题。")


# ======================================================================
def main():
    ap = argparse.ArgumentParser(description="myCobot 280 零位校准工具")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--status", action="store_true", help="只读状态")
    g.add_argument("--unlock", action="store_true", help="进自由模式（可用手掰动）")
    g.add_argument("--lock", action="store_true", help="退出自由模式并锁住")
    g.add_argument("--zero-test", action="store_true", help="慢速回全 0，判断是否已校准")
    g.add_argument("--save-zero", action="store_true",
                   help="把当前锁住的姿态记为 0°（不移动，最安全）")
    g.add_argument("--write", action="store_true", help="松闸→手摆零位→写零点")
    ap.add_argument("--speed", type=int, default=20, help="移动速度 1~100（默认 20）")
    ap.add_argument("--joints", type=str, default="1,2,3,4,5,6",
                    help="--save-zero 时只写这些关节，例如 5,6（默认全部）")
    args = ap.parse_args()

    # 参数校验放在开串口之前：格式错就别去碰硬件
    joints = None
    if args.save_zero:
        try:
            joints = [int(x) for x in str(args.joints).replace(" ", "").split(",") if x]
        except ValueError:
            sys.exit(f"--joints 格式不对：{args.joints!r}，应形如 5,6")
        if not joints or any(j < 1 or j > 6 for j in joints):
            sys.exit(f"--joints 只能是 1~6 的逗号列表：{joints}")

    cfg = load_yaml(ROOT / "config" / "hardware.yaml")
    mc = open_arm(cfg)
    try:
        if args.status:
            cmd_status(mc, cfg)
        elif args.unlock:
            cmd_unlock(mc, cfg)
        elif args.lock:
            cmd_lock(mc, cfg)
        elif args.zero_test:
            cmd_zero_test(mc, cfg, args.speed)
        elif args.save_zero:
            cmd_save_zero(mc, cfg, joints)
        else:
            cmd_write(mc, cfg)
    except KeyboardInterrupt:
        print("\n\n  已中断（Ctrl+C）。舵机保持当前状态，没有写任何东西。")
        return 130
    finally:
        mc.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
