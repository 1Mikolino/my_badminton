# -*- coding: utf-8 -*-
"""真机后端：myCobot 280（M5Stack 版）+ pymycobot。

**当前状态：骨架 + 只读通道。**

    能做的：连串口、读 6 轴角度/编码器/夹爪/上电状态、保持控制节拍、关串口。
    没做的：所有会动或需要未接硬件的通道 —— 一律**明确报错**，绝不返回假数据。

这条“宁可报错也不编数据”的原则是本文件的核心：
如果 `read_arm()` 随便凑一个 3 自由度状态返回，上层规划会基于错的位姿算出错的
关节目标；如果 `command_arm_joints()` 静默丢弃指令，上层会以为机械臂在动。
两种都比直接抛异常危险得多。

两处被显式挡住的地方（`read_arm` / `command_arm_joints`）都写清了缺什么，见方法说明。
"""

import time
from dataclasses import dataclass, field

import numpy as np

from hal.base import ArmState, ChassisState, RobotHAL


# ======================================================================
# 异常
# ======================================================================
class MotionNotAllowed(RuntimeError):
    """安全闸门：`config/hardware.yaml` 的 `allow_motion` 还是 false。"""


class NotConnected(RuntimeError):
    """这个通道对应的硬件还没接（底盘 / 相机 / 另一台机械臂）。"""


# ======================================================================
# 原始读数（6 轴，不做任何自由度映射）
# ======================================================================
@dataclass
class RawArmReading:
    """myCobot 的原始读数。单位保持硬件原样（角度是**度**）。"""

    angles_deg: np.ndarray = field(default_factory=lambda: np.zeros(6))
    encoders: np.ndarray = None
    gripper: int = None
    power_on: bool = None

    def __repr__(self):
        a = np.round(self.angles_deg, 2).tolist()
        return (f"RawArmReading(angles_deg={a}, encoders={self.encoders}, "
                f"gripper={self.gripper}, power_on={self.power_on})")


# ======================================================================
# 后端
# ======================================================================
class RealBackend(RobotHAL):
    """一台真实机械臂。底盘/相机/第二台手臂都还没接。

    用法：

        cfg = load_yaml("config/hardware.yaml")
        rb = RealBackend(cfg, arm_cfg)      # 只开串口，不动
        rb.read_arm_raw("left")             # 6 轴角度等
        rb.close()
    """

    def __init__(self, cfg, arm_cfg=None, side="left", camera=None, mc=None):
        """
        Args:
            cfg      : config/hardware.yaml 的内容
            arm_cfg  : config/arm.yaml（做 3 自由度映射时要用，现在先存着）
            side     : 这台实体臂对应哪一侧（"left" / "right"）
            camera   : 可选，无参可调用对象，返回 (pos(3,), vel(3,))。
                       真机感知的入口；为 None 时 `ball_state()` 报错。
            mc       : 已构造好的 pymycobot 客户端（测试注入用，正常不用传）
        """
        self.cfg = dict(cfg or {})
        self.arm_cfg = arm_cfg
        self.side = side
        self.camera = camera

        self.port = str(self.cfg.get("port", "COM3"))
        self.baud = str(self.cfg.get("baud", 115200))
        self.timeout = float(self.cfg.get("timeout", 0.5))
        self.model = str(self.cfg.get("model", "mycobot_280"))
        self.gripper_id = int(self.cfg.get("gripper_id", 1))

        hz = float(self.cfg.get("ctrl_hz", 50))
        if hz <= 0:
            raise ValueError(f"ctrl_hz 必须为正，收到 {hz}")
        self._dt = 1.0 / hz

        self._allow_motion = bool(self.cfg.get("allow_motion", False))
        self._mc = mc if mc is not None else self._open()

        # 权威限位（pymycobot 的 MyCobot280 限位表）；用于发送前的软限位检查
        lim = self.cfg.get("limits", {}) or {}
        self.coords_min = np.asarray(
            lim.get("coords_min", [-281.45, -281.45, -70.0, -180.0, -180.0, -180.0]),
            dtype=float)
        self.coords_max = np.asarray(
            lim.get("coords_max", [281.45, 281.45, 412.67, 180.0, 180.0, 180.0]),
            dtype=float)
        self.angles_min = np.asarray(
            lim.get("angles_min", [-168.0, -140.0, -150.0, -150.0, -155.0, -180.0]),
            dtype=float)
        self.angles_max = np.asarray(
            lim.get("angles_max", [168.0, 140.0, 150.0, 150.0, 160.0, 180.0]),
            dtype=float)
        self.soft_margin_mm = float(self.cfg.get("soft_margin_mm", 5.0))
        self.default_speed = int(self.cfg.get("speed", 10))

        self._t0 = time.perf_counter()
        self._n_steps = 0

    # ------------------------------------------------------------------
    # 连接
    # ------------------------------------------------------------------
    def _open(self):
        """导入 pymycobot 并打开串口。

        pymycobot 只在这里 import：这样 `import hal` / 仿真路径完全不依赖真机库，
        没装 pymycobot 的机器照样能跑全部仿真测试。
        """
        try:
            from pymycobot import MyCobot280
        except ImportError as e:      # pragma: no cover - 取决于环境
            raise ImportError(
                "真机后端需要 pymycobot（pip install pymycobot）；"
                "只跑仿真不需要它。") from e

        try:
            return MyCobot280(self.port, self.baud, timeout=self.timeout)
        except Exception as e:        # 串口被占用 / 不存在 / 驱动没装
            raise ConnectionError(
                f"打不开串口 {self.port}@{self.baud}：{type(e).__name__}: {e}\n"
                f"  常见原因：串口被别的程序（MyStudio/Arduino/上次没关的脚本）占用。"
            ) from e

    def close(self):
        """关串口（不发任何指令）。"""
        if self._mc is not None:
            try:
                self._mc.close()
            finally:
                self._mc = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # ------------------------------------------------------------------
    # RobotHAL：世界
    # ------------------------------------------------------------------
    @property
    def dt(self):
        """控制周期 1/ctrl_hz（默认 20 ms —— 真机串口往返 ~3 ms/次，50 Hz 现实）。"""
        return self._dt

    def step(self):
        """等下一个控制节拍（真机上"推进世界"就是等时间）。"""
        self._n_steps += 1
        target = self._t0 + self._n_steps * self._dt
        delay = target - time.perf_counter()
        if delay > 0:
            time.sleep(delay)

    # ------------------------------------------------------------------
    # RobotHAL：感知（视觉还没接）
    # ------------------------------------------------------------------
    def ball_state(self):
        if self.camera is None:
            raise NotConnected(
                "ball_state: 视觉还没接。真机没有 MuJoCo 真值，必须由相机给出\n"
                "  (pos(3,), vel(3,))。构造时传 camera=你的回调即可：\n"
                "      RealBackend(cfg, arm_cfg, camera=my_tracker)")
        return self.camera()

    def set_ball_state(self, pos, vel):
        raise NotImplementedError("真机不能直接设置球的状态（只有仿真能）")

    # ------------------------------------------------------------------
    # RobotHAL：底盘（还没接）
    # ------------------------------------------------------------------
    def read_chassis(self, side) -> ChassisState:
        raise NotConnected(
            f"read_chassis({side!r}): 底盘还没接。当前只有一台固定安装的机械臂，\n"
            f"  没有全向底盘硬件，所以没有底盘状态可读。")

    def command_chassis_velocity(self, side, v_xy) -> None:
        raise NotConnected(
            f"command_chassis_velocity({side!r}): 底盘还没接，无处下发电机指令。")

    # ------------------------------------------------------------------
    # RobotHAL：机械臂
    # ------------------------------------------------------------------
    def read_arm(self, side) -> ArmState:
        self._check_side(side)
        raise NotImplementedError(
            "read_arm: 6 轴 → 3 自由度 [yaw, pitch, ext] 的映射还没标定，\n"
            "  所以这里不返回 ArmState（返回假位姿比报错危险得多）。缺三件事：\n"
            "    1) 零位校准 —— 现在 J2 读到 137°，已超出 myCobot 280 公开的 −135°~90°；\n"
            "    2) 用哪两个关节映射 yaw/pitch，以及零位偏移量和符号；\n"
            "    3) ext（伸缩量）在实机上怎么表达 —— myCobot 280 没有移动副（无伸缩关节）。\n"
            "  要原始数据请用 read_arm_raw()。")

    def read_racket(self, side):
        """末端（当前是夹爪尖端，将来挂球拍则加偏移）位置，**单位 m**。

        ⚠ 坐标系：这是固件回报的、**以机械臂底座为原点**的坐标
           （x 前 / y 左 / z 上，底座在 z=0）。
           要换成场地世界坐标，还需要"底座装在场地哪里、朝向如何"这个安装变换，
           目前还没有标定 —— 所以这里只报底座坐标系，不假装知道世界坐标。
        """
        self._check_side(side)
        self._ensure_open()
        c = self._mc.get_coords()
        if not isinstance(c, (list, tuple)) or len(c) < 3:
            raise ConnectionError(
                f"读末端坐标失败（get_coords 返回 {c!r}；-1 表示没有应答）。\n"
                f"  检查屏幕是否选中 USB UART / Atom 是否 ok。")
        return np.asarray(c[:3], dtype=float) / 1000.0

    def read_arm_raw(self, side, full=False) -> RawArmReading:
        """读 6 轴原始角度（度）。不做任何自由度映射。

        Args:
            full: 额外读编码器/夹爪/上电状态（多 3 次串口往返，约 +10 ms）
        """
        self._check_side(side)
        self._ensure_open()
        angles = self._mc.get_angles()
        if not isinstance(angles, (list, tuple)) or len(angles) != 6:
            raise ConnectionError(
                f"读关节角失败（get_angles 返回 {angles!r}；-1 表示没有应答）。\n"
                f"  按顺序排查：① M5Stack 屏幕选中 USB UART 并按 OK "
                f"② 屏幕 Atom 显示 ok ③ {self.port} 是否被别的程序占用 "
                f"④ 机械臂是否上电")
        out = RawArmReading(angles_deg=np.asarray(angles, dtype=float))
        if full:
            out.encoders = self._maybe(self._mc.get_encoders)
            out.gripper = self._maybe(lambda: self._mc.get_gripper_value())
            out.power_on = self._maybe(self._mc.is_power_on)
        return out

    def command_arm_joints(self, side, q_target, v_max=None) -> None:
        self._check_side(side)
        self._require_motion("command_arm_joints（会让机械臂动）")
        # 闸门打开后才走到这里；6 轴映射仍没实现，所以仍然不动。
        raise NotImplementedError(
            "command_arm_joints: 闸门已开，但 3 自由度 → 6 轴的映射还没实现，\n"
            "  所以依然不会下发指令。真机请改用 command_racket_pose()（笛卡尔）。")

    def command_racket_pose(self, side, pos, max_speed=None):
        """笛卡尔目标 → 固件 send_coords（实测可用，不需要自研 6 轴逆解）。

        Args:
            pos       : 目标末端位置，**单位 m**，机械臂底座坐标系（x 前/y 左/z 上）
            max_speed : pymycobot 的速度值 1~100；给向量时取最小分量。
                        不给就用 config/hardware.yaml 的 speed。

        姿态（rx/ry/rz）沿用当前位姿 —— 现在只控制"去哪"，不控制"朝向哪"。
        """
        self._check_side(side)
        self._require_motion("command_racket_pose（会让机械臂动）")
        self._ensure_open()

        target_mm = np.asarray(pos, dtype=float).ravel() * 1000.0
        if target_mm.shape != (3,):
            raise ValueError(f"目标必须是 3 维 (x, y, z)，收到 {np.shape(pos)}")
        if not np.all(np.isfinite(target_mm)):
            raise ValueError(f"目标含 NaN/Inf：{target_mm.tolist()}")

        # 软限位：离硬限位留 soft_margin_mm，把超程挡在发送之前
        lo = self.coords_min[:3] + self.soft_margin_mm
        hi = self.coords_max[:3] - self.soft_margin_mm
        bad = (target_mm < lo) | (target_mm > hi)
        if np.any(bad):
            which = ["x", "y", "z"]
            detail = ", ".join(
                f"{which[i]}={target_mm[i]:.1f} 越界" for i in range(3) if bad[i])
            raise ValueError(
                f"目标 {np.round(target_mm, 1).tolist()} mm 超出软限位（{detail}）；"
                f"允许范围 x/y/z ∈ {np.round(lo, 1).tolist()} ~ {np.round(hi, 1).tolist()}")

        # 环境安全盒：pymycobot 的限位不知道周围有墙，必须再过一道人工标定的包络。
        # 没配置就抛 WorkspaceNotConfigured —— 宁可不能用，也不能靠猜一个"大概安全"的盒子。
        from hal.safety import check_workspace
        check_workspace(self.cfg, {"目标": target_mm})

        cur = self._mc.get_coords()
        if not isinstance(cur, (list, tuple)) or len(cur) < 6:
            raise ConnectionError(
                f"读不到当前姿态（get_coords 返回 {cur!r}）。检查屏幕 USB UART / Atom ok。")
        coords = [float(target_mm[0]), float(target_mm[1]), float(target_mm[2]),
                  float(cur[3]), float(cur[4]), float(cur[5])]

        if max_speed is None:
            speed = self.default_speed
        elif np.isscalar(max_speed):
            speed = int(max_speed)
        else:
            speed = int(np.min(np.abs(np.asarray(max_speed, dtype=float))))
        speed = max(1, min(100, speed))

        try:
            return self._mc.send_coords(coords, speed, 1)      # mode 1 = 直线插值
        except Exception as e:                                  # noqa: BLE001
            raise ValueError(
                f"send_coords 被固件/客户端拒绝：{type(e).__name__}: {e}") from e

    # ------------------------------------------------------------------
    # RobotHAL：复位
    # ------------------------------------------------------------------
    def reset(self) -> None:
        self._require_motion("reset()（会让机械臂回 home）")
        raise NotImplementedError("reset: 闸门已开，但回 home 的轨迹还没实现。")

    # ------------------------------------------------------------------
    # 额外的诊断/便捷接口
    # ------------------------------------------------------------------
    def is_power_on(self):
        self._ensure_open()
        return self._maybe(self._mc.is_power_on)

    def read_gripper(self):
        """读夹爪角度（度）。"""
        self._ensure_open()
        return self._maybe(lambda: self._mc.get_gripper_value(self.gripper_id))

    @property
    def allow_motion(self):
        return self._allow_motion

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------
    def _check_side(self, side):
        if side != self.side:
            raise NotConnected(
                f"只接了一台机械臂（side={self.side!r}），没有 {side!r} 这台。")

    def _ensure_open(self):
        if self._mc is None:
            raise ConnectionError(
                f"串口已关闭（{self.port}）。重新构造一个 RealBackend 再用。")

    def _require_motion(self, what):
        """运动安全闸门。**必须在碰硬件之前调用。**"""
        if not self._allow_motion:
            raise MotionNotAllowed(
                f"{what} 被安全闸门拦下：config/hardware.yaml 里 "
                f"allow_motion 还是 false。\n"
                f"  打开之前必须完成：① 零位校准 ② 6 轴逆解 + 3→6 轴映射\n"
                f"  ③ 确认周围净空（上次读到 z ≈ 15 mm，贴着桌面）。")

    @staticmethod
    def _maybe(fn, default=None):
        """可选诊断量：读不到就返回默认值（不影响主线）。"""
        try:
            return fn()
        except Exception:      # noqa: BLE001 - 诊断量读不到不算失败
            return default
