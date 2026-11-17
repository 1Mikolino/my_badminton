# -*- coding: utf-8 -*-
"""硬件抽象层（HAL）。

    from hal import RobotHAL, SimBackend, ArmState, ChassisState

当前只有一个后端：`SimBackend`（MuJoCo）。
以后接真机时新增 `RealBackend`，实现同一套 `RobotHAL` 接口即可，
算法层（agent / hit_plan / estimator ...）一行都不用改。
"""

from hal.base import ArmState, ChassisState, RobotHAL
from hal.sim_backend import SimBackend

__all__ = ["RobotHAL", "ArmState", "ChassisState", "SimBackend"]
