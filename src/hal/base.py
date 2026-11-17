# -*- coding: utf-8 -*-
"""硬件抽象层（HAL）接口定义。

设计目标：
    算法层（agent / hit_plan / estimator / return_shot ...）只依赖本文件的
    `RobotHAL` 接口，不再直接接触 MuJoCo。这样：
        仿真 ──→ SimBackend（当前实现）
        真机 ──→ RealBackend（以后实现，例如 myCobot + pymycobot）
    替换后端时算法层一行不用改。

单位约定（全项目统一）
    长度 m   角度 rad   线速度 m/s   角速度 rad/s   力 N   力矩 N·m

为什么"机械臂"用【关节角目标 + 速度上限】而不是力矩：
    · 仿真里用「PD + 重力补偿 + 自适应增益」是把指令追成关节角目标，效果最好；
    · 真机 myCobot 提供 `send_angles(angles, speed)`，天然就是"目标角 + 速度"；
    · 力矩接口两者不通用（真机不接受力矩），所以放在后端内部实现。
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


# ======================================================================
# 数据结构
# ======================================================================
@dataclass
class ChassisState:
    """底盘状态（世界坐标，m 和 m/s）。"""
    pos: np.ndarray = field(default_factory=lambda: np.zeros(2))
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))


@dataclass
class ArmState:
    """机械臂状态。

    angles / velocities 依次是 [yaw, pitch, ext]：
        yaw   rad
        pitch rad（正 = 向下）
        ext   m  （伸缩量，伸展长度 = base_length + ext）
    """
    angles: np.ndarray = field(default_factory=lambda: np.zeros(3))
    velocities: np.ndarray = field(default_factory=lambda: np.zeros(3))
    racket_pos: np.ndarray = field(default_factory=lambda: np.zeros(3))


# ======================================================================
# 接口
# ======================================================================
class RobotHAL(ABC):
    """机器人硬件抽象层的接口。

    算法层每个控制周期大致这样用：

        hal.step()                              # 推进世界（或等待节拍）
        state = hal.read_arm("left")            # 读关节/球拍状态
        hal.command_arm_joints("left", q, vmax) # 下发关节目标
        cs = hal.read_chassis("left")           # 读底盘
        hal.command_chassis_velocity("left", v) # 下发底盘速度
    """

    SIDES = ("left", "right")

    # ------------------------------------------------------------------
    # 世界
    # ------------------------------------------------------------------
    @property
    @abstractmethod
    def dt(self) -> float:
        """控制周期（s）。"""

    @abstractmethod
    def step(self) -> None:
        """推进一个控制周期。

        仿真后端 = 物理引擎推进一步；真机后端 = 等待下一个控制节拍。
        """

    # ------------------------------------------------------------------
    # 感知
    # ------------------------------------------------------------------
    @abstractmethod
    def ball_state(self):
        """返回羽毛球的 (位置(3,), 速度(3,))。

        仿真里这是"真值"（相当于开挂）；真机上应该由视觉给出估计值。
        """

    @abstractmethod
    def set_ball_state(self, pos, vel):
        """直接设置球的位置与速度。

        仅仿真/调试可用；真机后端应抛 NotImplementedError。
        """

    # ------------------------------------------------------------------
    # 底盘
    # ------------------------------------------------------------------
    @abstractmethod
    def read_chassis(self, side) -> ChassisState:
        """读底盘位置与速度。"""

    @abstractmethod
    def command_chassis_velocity(self, side, v_xy) -> None:
        """下发底盘速度指令 (vx, vy)，m/s。"""

    # ------------------------------------------------------------------
    # 机械臂
    # ------------------------------------------------------------------
    @abstractmethod
    def read_arm(self, side) -> ArmState:
        """读关节角、关节速度、球拍世界坐标。"""

    @abstractmethod
    def command_arm_joints(self, side, q_target, v_max) -> None:
        """下发关节目标角 + 各关节最大速度。

        q_target : (3,) [yaw, pitch, ext]，rad / rad / m
        v_max    : (3,) [ω_yaw, ω_pitch, v_ext]，rad/s / rad/s / m/s
        """

    # ------------------------------------------------------------------
    # 复位
    # ------------------------------------------------------------------
    @abstractmethod
    def reset(self) -> None:
        """把两台机器人和球复位到初始状态。"""

    # ------------------------------------------------------------------
    # 便捷方法（默认实现，后端可以覆盖）
    # ------------------------------------------------------------------
    def read_all_arms(self):
        return {s: self.read_arm(s) for s in self.SIDES}

    def read_all_chassis(self):
        return {s: self.read_chassis(s) for s in self.SIDES}

    # ------------------------------------------------------------------
    # 意图级接口（笛卡尔）：算法层真正想要的
    # ------------------------------------------------------------------
    def read_racket(self, side):
        """末端（球拍中心）的世界坐标 (3,)，单位 m。

        为什么要有这条而不只有 `read_arm()`：
            算法层真正关心的是"球拍在哪、要去哪"，而不是"某套关节参数化"。
            `[yaw, pitch, ext]` 是**仿真机器人**的参数化；真机是 6 轴、没有伸缩副，
            两者没有天然对应关系。用笛卡尔坐标表达意图，两个后端都能实现：
                SimBackend  → 正解算出来
                RealBackend → 固件回报的末端坐标（get_coords）
        默认实现直接取 `read_arm().racket_pos`，所以只实现 `read_arm` 的后端自动可用。
        """
        return np.asarray(self.read_arm(side).racket_pos, dtype=float).copy()

    def command_racket_pose(self, side, pos, max_speed=None):
        """让末端移动到世界坐标 `pos` (3,)，单位 m。

        `max_speed` 的含义由后端决定（仿真里是各关节速度上限向量）；
        真机后端可以忽略它，或换算成 send 的 speed。

        没实现的后端会抛 NotImplementedError —— 这是**故意的**：
        宁可明确报错，也不要把笛卡尔目标悄悄当成关节角去发。
        """
        raise NotImplementedError(
            f"{type(self).__name__} 没有实现 command_racket_pose()："
            f"这个后端只支持关节空间指令。")
