# -*- coding: utf-8 -*-
"""硬件抽象层（HAL）。

    from hal import RobotHAL, SimBackend, ArmState, ChassisState
    from hal import RealBackend          # 惰性导出：只在真的要接真机时才 import

两个后端：
    SimBackend  —— MuJoCo 仿真（默认，算法层开发/回归都用它）
    RealBackend —— 真机 myCobot 280（骨架 + 只读通道，运动被安全闸门挡着）

`RealBackend` 用 PEP 562 的模块级 `__getattr__` **惰性导出**：这样
`import hal` / 全部仿真测试都不需要装 pymycobot，也不需要插着机械臂。
"""

from hal.base import ArmState, ChassisState, RobotHAL
from hal.sim_backend import SimBackend

__all__ = ["RobotHAL", "ArmState", "ChassisState", "SimBackend", "RealBackend"]


def __getattr__(name):
    """惰性导出 RealBackend（避免 import hal 就拉进 pymycobot）。"""
    if name == "RealBackend":
        from hal.real_backend import RealBackend
        return RealBackend
    raise AttributeError(f"module 'hal' has no attribute {name!r}")
