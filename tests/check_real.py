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


def _print_calibration_note(angles_deg, encoders):
    """打印角度/编码器原始数据，并说明**为什么光看这两个数判不出校准状态**。

    曾经想用「反推零点 = 编码器 + 符号·角度·(4096/360)」来判断固件里有没有
    逐关节校准偏移 —— 这是循环论证：角度本来就是固件拿编码器算出来的，
    代回去必然等于舵机中位 2048。所以这里只摆事实，不下结论。
    """
    print("         原始读数（角度与编码器）")
    print(f"           {'关节':<5}{'编码器':>7}{'角度(°)':>10}")
    for i in range(6):
        print(f"           J{i + 1:<4}{encoders[i]:7.0f}{angles_deg[i]:10.2f}")
    print(f"          ℹ 角度 = f(编码器)，所以无法由这两者反推校准偏移（循环论证）。")
    print(f"            判定校准状态只有一条路：把手臂摆到机械零位，看角度是否全 0：")
    print(f"            python tools/calibrate_real.py --zero-test")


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
    section("【1b】真机笛卡尔指令的软限位（替身客户端，不需要硬件）")
    # ------------------------------------------------------------------
    class _FakeArm:
        """记录 send_coords 的替身：不碰串口，也永远不会让机械臂动。"""

        def __init__(self, coords):
            self.coords = list(coords)
            self.sent = []

        def get_coords(self):
            return list(self.coords)

        def send_coords(self, coords, speed, mode=None):
            self.sent.append((list(coords), speed, mode))
            return 1

        def close(self):
            pass

    cfg_motion = dict(cfg)
    cfg_motion["allow_motion"] = True          # 只为测限位逻辑；用的是替身，不会动
    cfg_motion["workspace"] = {"enabled": True,     # 测试用的安全盒（不是真实标定）
                              "x_min": -200.0, "x_max": 200.0,
                              "y_min": -200.0, "y_max": 200.0,
                              "z_min": 50.0, "z_max": 410.0}
    fake = _FakeArm([-1.9, -20.2, 413.3, 83.5, 78.9, -165.5])
    rb2 = RealBackend(cfg_motion, arm_cfg, mc=fake)

    ok, e = raises(lambda: rb2.command_racket_pose("left", [0.0, 0.0, 0.50]), Exception)
    check("z 超过上限 412.67 mm → 发送前就被拒绝",
          ok and isinstance(e, ValueError) and "软限位" in str(e),
          f"{type(e).__name__}: {str(e).splitlines()[0] if e else ''}")
    check("被拒时一条 send_coords 都没发出去", not fake.sent,
          f"已发送 {len(fake.sent)} 条")

    ok, e = raises(lambda: rb2.command_racket_pose("left", [0.0, 0.0, float("nan")]),
                   Exception)
    check("目标含 NaN → 拒绝", ok and isinstance(e, ValueError), f"{type(e).__name__}")

    rb2.command_racket_pose("left", [0.0, -0.02, 0.40])
    sent_ok = (len(fake.sent) == 1
               and abs(fake.sent[0][0][0] - 0.0) < 1e-6
               and abs(fake.sent[0][0][2] - 400.0) < 1e-6
               and fake.sent[0][0][3:] == fake.coords[3:])   # 姿态沿用当前
    check("合法目标 → 发一次 send_coords，z 换算成 mm、姿态沿用当前", sent_ok,
          f"发出 {fake.sent[0][0] if fake.sent else '无'}，速度 {fake.sent[0][1] if fake.sent else '-'}")

    # 闸门（用真实配置 allow_motion=false）必须仍然拦住
    rb3 = RealBackend(cfg, arm_cfg, mc=_FakeArm([0, 0, 300, 0, 0, 0]))
    ok, e = raises(lambda: rb3.command_racket_pose("left", [0.0, 0.0, 0.30]), Exception)
    check("allow_motion=false 时笛卡尔指令也被闸门拦住",
          ok and type(e).__name__ == "MotionNotAllowed", f"{type(e).__name__}")

    # 环境安全盒：没有它就不许动（2026.11.22 撞墙事故的直接教训）
    cfg_nobox = dict(cfg)
    cfg_nobox["allow_motion"] = True
    cfg_nobox.pop("workspace", None)
    fake2 = _FakeArm([0, 0, 300, 0, 0, 0])
    rb4 = RealBackend(cfg_nobox, arm_cfg, mc=fake2)
    ok, e = raises(lambda: rb4.command_racket_pose("left", [0.0, 0.0, 0.30]), Exception)
    check("没配置环境安全盒 → 拒绝运动",
          ok and type(e).__name__ == "WorkspaceNotConfigured",
          f"{type(e).__name__}: {str(e).splitlines()[0] if e else ''}")
    check("被安全盒拒绝时一条 send_coords 都没发", not fake2.sent,
          f"已发送 {len(fake2.sent)} 条")

    cfg_box = dict(cfg_nobox)
    cfg_box["workspace"] = {"enabled": True,
                            "x_min": -100.0, "x_max": 100.0,
                            "y_min": -100.0, "y_max": 100.0,
                            "z_min": 50.0, "z_max": 250.0}
    fake3 = _FakeArm([0, 0, 300, 0, 0, 0])
    rb5 = RealBackend(cfg_box, arm_cfg, mc=fake3)
    ok, e = raises(lambda: rb5.command_racket_pose("left", [0.0, 0.0, 0.30]), Exception)
    check("目标在安全盒外 → 拒绝（z=300 超出 50~250）",
          ok and isinstance(e, ValueError) and "安全盒" in str(e),
          f"{type(e).__name__}")
    check("盒外被拒时同样一条都没发", not fake3.sent,
          f"已发送 {len(fake3.sent)} 条")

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

    # 先探一下"到底有没有人应答"。pymycobot 拿不到应答时返回 -1。
    # 这不属于代码缺陷，而是"机械臂没进入 USB UART 远程模式"（人在屏幕上的操作），
    # 所以判 SKIP 而不是 FAIL —— 和"没插线"是同一类情况。
    try:
        power = rb.is_power_on()
    except Exception:                 # noqa: BLE001
        power = None
    if power not in (0, 1):
        skip("机械臂没有应答（不在 USB UART 远程模式）",
             f"is_power_on = {power!r}（-1 = 没有应答）。请在 M5Stack 屏幕上选中\n"
             f"         USB UART 并按 OK，等 Atom 显示 ok 后重跑本脚本。")
        rb.close()
        return _summary()

    try:
        check("机械臂已上电", power == 1, f"is_power_on = {power}")

        raw = rb.read_arm_raw("left", full=True)
        a = raw.angles_deg
        check("读到 6 轴角度", a.shape == (6,) and np.all(np.abs(a) <= 360),
              f"angles = {np.round(a, 2).tolist()}°")
        check("编码器可读", raw.encoders is not None and len(raw.encoders) == 6,
              f"encoders = {raw.encoders}")
        check("夹爪可读", raw.gripper is not None,
              f"gripper = {raw.gripper}°（id {cfg.get('gripper_id')}）")

        r = rb.read_racket("left")
        check("read_racket 给出末端坐标（m，底座坐标系）",
              r.shape == (3,) and np.all(np.isfinite(r))
              and 0.0 < float(np.linalg.norm(r)) < 0.6,
              f"racket = {np.round(r, 4).tolist()} m（= "
              f"{np.round(r * 1000, 1).tolist()} mm）")

        # 提示性信息：不算通过/失败，但很值得看
        if a[1] > 90.0 or a[1] < -135.0:
            print(f"         ⚠ J2 = {a[1]:.2f}°，超出 myCobot 280 公开的 −135°~90°：")
            print(f"           大概率没做零位校准，真机运动学之前必须先校准。")
        if raw.gripper is not None:
            print(f"         提示：夹爪角度 {raw.gripper}° 是实测值，可用来确认夹爪通不通。")

        if raw.encoders is not None:
            _print_calibration_note(a, np.asarray(raw.encoders, float))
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
