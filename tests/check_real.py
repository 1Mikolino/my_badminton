# -*- coding: utf-8 -*-
"""接真机（只读）自检：验证 HAL 的真机后端能连上、能读状态，并且**不会乱动**。

用法：
    python tests/check_real.py

设计原则：**没接机械臂时自动 SKIP（退出码 0）**，这样没硬件的机器上
全套回归照样是绿的；接了硬件就把每一项都真的验一遍。

验收内容：
    [0] 导入隔离：import hal 不会拉进 pymycobot（仿真不需要真机库）
    [1] 配置：config/hardware.yaml 齐全，且运动闸门默认关闭
    [2] 端口：配置里的串口真的存在
    [3] 连接与只读：能开串口、读到 6 轴角度 / 编码器 / 夹爪 / 上电状态
    [4] 安全闸门：任何运动指令都被拦下，**而且一个字节都没发出去**
    [5] 未接的通道：底盘/相机/3 自由度映射都明确报错，不返回假数据
    [6] 关闭：close() 之后端口真的释放了

⚠ 本脚本全程只发查询指令，不会让机械臂动一个毫米。
"""

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "src" / "simulation"))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


_results = []
_skipped = []


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if detail:
        print(f"         {detail}")
    return ok


def skip(name, why=""):
    _skipped.append(name)
    print(f"  [SKIP] {name}")
    if why:
        print(f"         {why}")
    return True


def section(title):
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def raises(fn, *exc_types):
    """调用 fn，返回 (是否抛了预期异常, 异常对象)。"""
    try:
        fn()
    except exc_types as e:            # noqa: BLE001
        return True, e
    except Exception as e:            # noqa: BLE001 - 抛错类型不对也算失败
        return False, e
    return False, None


# ======================================================================
class _Tripwire:
    """替身：任何人访问它就说明"本该拦住的运动指令碰到了硬件"。"""

    def __init__(self):
        self.touched = []

    def __getattr__(self, name):
        self.touched.append(name)
        raise AssertionError(f"闸门失效：居然碰了硬件 .{name}")


# ======================================================================
_COUNTS_PER_DEG = 4096.0 / 360.0        # Feetech STS3215：0~4095 对应 360°
_SERVO_MID = 2048.0                     # 舵机中位
# 各关节"角度 → 编码器"的符号（实测反推：J3 ≠ 其余）
_JOINT_SIGN = np.array([1.0, 1.0, -1.0, 1.0, 1.0, 1.0])


def _print_calibration_diag(angles_deg, encoders):
    """从（角度, 编码器）反推固件里的逐关节零点，判断校准状态。

    固件的映射是： angle = sign · (零点编码器 − encoder) / (4096/360)
    所以 零点编码器 = encoder + sign · angle · (4096/360)。

    如果六个关节的零点编码器都≈2048（舵机中位），说明固件里**没有任何
    逐关节零点偏移**。这有两种可能，光看数字分不开：
        (a) 从来没做过零位校准；
        (b) 装配时就把"舵机中位"和"机械零位"对齐了（那就不需要偏移）。
    唯一能分辨的办法：把手臂摆到机械零位，看 get_angles() 是不是全 0。
    """
    implied = encoders + _JOINT_SIGN * angles_deg * _COUNTS_PER_DEG
    dev = implied - _SERVO_MID
    print("         校准诊断（反推：每个关节被固件当作 0° 的编码器值）")
    print(f"           {'关节':<5}{'编码器':>7}{'角度(°)':>10}{'反推零点':>10}")
    for i in range(6):
        print(f"           J{i + 1:<4}{encoders[i]:7.0f}{angles_deg[i]:10.2f}"
              f"{implied[i]:10.1f}")
    if np.all(np.abs(dev) <= 3.0):
        print(f"          → 六个关节全是舵机中位 {_SERVO_MID:.0f}，"
              f"固件里没有逐关节零点偏移。")
        print(f"           要么没做过校准，要么装配时已对齐。"
              f"把手臂摆到机械零位看角度是否全 0 即可判定。")
    else:
        print(f"          → 存在逐关节偏移（最大偏离中位 {np.abs(dev).max():.0f} 个计数"
              f" ≈ {np.abs(dev).max() / _COUNTS_PER_DEG:.1f}°），说明固件写过校准。")


# ======================================================================
def main():
    section("真机（myCobot 280）· 只读自检")

    # ------------------------------------------------------------------
    section("【0】导入隔离：仿真路径不依赖 pymycobot")
    # ------------------------------------------------------------------
    import hal                                    # noqa: F401
    check("import hal 不会 import pymycobot",
          "pymycobot" not in sys.modules,
          f"sys.modules 里有 pymycobot = {'pymycobot' in sys.modules}")

    from hal import RealBackend, RobotHAL          # noqa: F401  (惰性导出)
    check("RealBackend 从 hal 惰性导出，且导入后仍不拉 pymycobot",
          "pymycobot" not in sys.modules,
          "真正开串口时才会 import（见 _open）")

    check("RealBackend 实现了 RobotHAL 的全部抽象方法",
          not (set(RobotHAL.__abstractmethods__) - set(dir(RealBackend))),
          f"抽象方法 {sorted(RobotHAL.__abstractmethods__)}")

    from config import load_yaml
    cfg = load_yaml(PROJECT_ROOT / "config" / "hardware.yaml")
    arm_cfg = load_yaml(PROJECT_ROOT / "config" / "arm.yaml")

    # ------------------------------------------------------------------
    section("【1】配置")
    # ------------------------------------------------------------------
    need = ("port", "baud", "ctrl_hz", "allow_motion")
    missing = [k for k in need if k not in cfg]
    check("hardware.yaml 含必需字段", not missing,
          f"port={cfg.get('port')}, baud={cfg.get('baud')}, "
          f"ctrl_hz={cfg.get('ctrl_hz')}" if not missing else f"缺 {missing}")
    check("运动闸门默认关闭（allow_motion = false）",
          cfg.get("allow_motion") is False,
          "改 true 之前必须先做零位校准 + 6 轴映射")

    # ------------------------------------------------------------------
    section("【2】端口是否存在")
    # ------------------------------------------------------------------
    try:
        from serial.tools import list_ports
    except ImportError:
        skip("pyserial 未安装", "pip install pyserial")
        return _summary()

    ports = {p.device: p.description for p in list_ports.comports()}
    print(f"  系统串口：{ports if ports else '(一个都没有)'}")
    if cfg["port"] not in ports:
        skip(f"没找到 {cfg['port']}",
             "机械臂没插 / 没上电 / 驱动没装？插上后重跑本脚本即可。")
        return _summary()
    check(f"配置的串口 {cfg['port']} 存在", True, ports[cfg["port"]])

    # ------------------------------------------------------------------
    section("【3】连接与只读读取")
    # ------------------------------------------------------------------
    try:
        rb = RealBackend(cfg, arm_cfg)
    except Exception as e:            # noqa: BLE001
        check("打开串口", False, f"{type(e).__name__}: {e}")
        return _summary()

    check("打开串口", True, f"{cfg['port']}@{cfg['baud']}，"
                            f"dt = {rb.dt * 1000:.1f} ms（{1 / rb.dt:.0f} Hz）")

    try:
        power = rb.is_power_on()
        check("机械臂已上电", bool(power), f"is_power_on = {power}")

        raw = rb.read_arm_raw("left", full=True)
        a = raw.angles_deg
        check("读到 6 轴角度", a.shape == (6,) and np.all(np.abs(a) <= 360),
              f"angles = {np.round(a, 2).tolist()}°")
        check("编码器可读", raw.encoders is not None and len(raw.encoders) == 6,
              f"encoders = {raw.encoders}")
        check("夹爪可读", raw.gripper is not None,
              f"gripper = {raw.gripper}°（id {cfg.get('gripper_id')}）")

        # 提示性信息：不算通过/失败，但很值得看
        if a[1] > 90.0 or a[1] < -135.0:
            print(f"         ⚠ J2 = {a[1]:.2f}°，超出 myCobot 280 公开的 −135°~90°：")
            print(f"           大概率没做零位校准，真机运动学之前必须先校准。")
        if raw.gripper is not None:
            print(f"         提示：夹爪角度 {raw.gripper}° 是实测值，可用来确认夹爪通不通。")

        if raw.encoders is not None:
            _print_calibration_diag(a, np.asarray(raw.encoders, float))
    except Exception as e:            # noqa: BLE001
        check("只读读取", False, f"{type(e).__name__}: {e}")

    # ------------------------------------------------------------------
    section("【4】安全闸门：运动指令被拦下，且不碰硬件")
    # ------------------------------------------------------------------
    trip = _Tripwire()
    real_mc = rb._mc
    rb._mc = trip
    try:
        ok, e = raises(lambda: rb.command_arm_joints("left", [0, 0, 0], [1, 1, 1]),
                       Exception)
        check("command_arm_joints 被运动闸门拦下",
              ok and type(e).__name__ == "MotionNotAllowed",
              f"{type(e).__name__}: {str(e).splitlines()[0] if e else ''}")
        check("拦下时**没有**碰硬件（零串口访问）", not trip.touched,
              f"被访问过的属性：{trip.touched or '无'}")

        ok2, e2 = raises(rb.reset, Exception)
        check("reset() 同样被拦下",
              ok2 and type(e2).__name__ == "MotionNotAllowed",
              f"{type(e2).__name__}")
        check("reset() 拦下时也没有碰硬件", not trip.touched,
              f"被访问过的属性：{trip.touched or '无'}")
    finally:
        rb._mc = real_mc

    # ------------------------------------------------------------------
    section("【5】未接的通道必须明确报错（不返回假数据）")
    # ------------------------------------------------------------------
    ok, e = raises(rb.ball_state, Exception)
    check("ball_state() 报错（视觉没接）",
          ok and type(e).__name__ == "NotConnected",
          f"{type(e).__name__}: {str(e).splitlines()[0] if e else ''}")

    ok, e = raises(lambda: rb.read_chassis("left"), Exception)
    check("read_chassis() 报错（底盘没接）",
          ok and type(e).__name__ == "NotConnected", f"{type(e).__name__}")

    ok, e = raises(lambda: rb.command_chassis_velocity("left", [0, 0]), Exception)
    check("command_chassis_velocity() 报错（底盘没接）",
          ok and type(e).__name__ == "NotConnected", f"{type(e).__name__}")

    ok, e = raises(lambda: rb.set_ball_state([0, 0, 0], [0, 0, 0]), Exception)
    check("set_ball_state() 报错（真机不能设球状态）",
          ok and isinstance(e, NotImplementedError), f"{type(e).__name__}")

    ok, e = raises(lambda: rb.read_arm("left"), Exception)
    msg = str(e) if e else ""
    check("read_arm() 报错，且说清缺'零位校准'和'伸缩'两件事",
          ok and isinstance(e, NotImplementedError)
          and "校准" in msg and "伸缩" in msg,
          f"{type(e).__name__}")

    ok, e = raises(lambda: rb.read_arm_raw("right"), Exception)
    check("读不存在的另一台臂报错",
          ok and type(e).__name__ == "NotConnected", f"{type(e).__name__}")

    # ------------------------------------------------------------------
    section("【6】关闭串口")
    # ------------------------------------------------------------------
    rb.close()
    check("close() 释放句柄", rb._mc is None)
    ok, e = raises(lambda: rb.read_arm_raw("left"), Exception)
    check("关闭后再读会明确报错（不是崩在 None 上）",
          ok and isinstance(e, ConnectionError), f"{type(e).__name__}")

    try:
        from serial import Serial
        sp = Serial(cfg["port"], int(cfg["baud"]), timeout=0.5)
        sp.close()
        check("端口已真正释放（能再次打开）", True)
    except Exception as e:            # noqa: BLE001
        check("端口已真正释放（能再次打开）", False,
              f"{type(e).__name__}: {e}")

    return _summary()


# ======================================================================
def _summary():
    n_pass = sum(_results)
    n_all = len(_results)
    print()
    print("=" * 72)
    if _skipped:
        print(f"结果：{n_pass} / {n_all} 项通过；硬件相关项已 SKIP {len(_skipped)} 处")
        print(f"      （{_skipped[0]} … 接上机械臂后重跑即可，退出码保持 0）")
    else:
        print(f"结果：{n_pass} / {n_all} 项通过")
    print("=" * 72)
    print("真机只读自检通过 ✅" if n_pass == n_all else "存在未通过项 ❌")
    return 0 if n_pass == n_all else 1


if __name__ == "__main__":
    sys.exit(main())
