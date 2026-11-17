# 硬件抽象层（HAL）

算法层唯一依赖的硬件接口。替换后端 = 从仿真切到真机，**算法层零改动**。

```
算法层（agent / hit_plan / estimator / return_shot）
        │
        ▼
   RobotHAL（本目录 base.py 定义的接口）
        │
   ┌────┴────┐
   ▼         ▼
SimBackend  RealBackend
(MuJoCo)    (myCobot + 底盘 + 相机) ← 待实现
```

## 接口一览（`base.py`）

| 方法 | 作用 |
|---|---|
| `dt` | 控制周期（s） |
| `step()` | 推进一个控制周期 |
| `ball_state()` | 球的 (位置, 速度) |
| `set_ball_state(pos, vel)` | 设置球状态（**仅仿真/调试**） |
| `read_chassis(side)` | 底盘 `(pos(2,), vel(2,))` |
| `command_chassis_velocity(side, v_xy)` | 底盘速度指令 m/s |
| `read_arm(side)` | `ArmState(angles(3,), velocities(3,), racket_pos(3,))` |
| `command_arm_joints(side, q_target, v_max)` | 关节目标角 + 每关节速度上限 |
| `reset()` | 复位 |

关节顺序统一为 `[yaw, pitch, ext]`（弧度 / 弧度 / 米）。

## 为什么机械臂接口是「关节角目标 + 速度上限」

- 仿真里用「PD + 重力补偿 + 自适应增益」把指令追成关节角，效果最好；
- 真机 myCobot 提供 `send_angles(angles, speed)`，天然就是"目标角 + 速度"；
- **力矩接口两边不通用**（真机不接受力矩），所以放在后端内部实现。

## 写一个 RealBackend 需要做什么

```python
# src/hal/real_backend.py（伪代码）
from pymycobot import MyCobot280
from hal.base import RobotHAL, ArmState, ChassisState

class RealBackend(RobotHAL):
    def __init__(self, cfg):
        self.arm = MyCobot280("/dev/ttyUSB0", 115200)
        self.cam = BallTracker(cfg)        # 你的视觉方案
        ...

    @property
    def dt(self): return 1.0 / 125         # 真机控制周期

    def step(self):
        time.sleep(self.dt)                # 等下一个控制节拍

    def ball_state(self):
        return self.cam.estimate()         # 相机 → 3D 位置 + 速度

    def set_ball_state(self, pos, vel):
        raise NotImplementedError("真机不能直接设置球的状态")

    def command_arm_joints(self, side, q_target, v_max):
        # 6-DOF 逆解 → 6 个关节角 → 只取前 3 个 / 或全部 6 个
        angles6 = six_dof_ik(q_target)
        speed = int(np.degrees(min(v_max[:2])) * 100)   # 换算成 pymycobot 的 speed
        self.arm.send_angles(angles6, speed)
```

**必须先解决的三个问题**（见项目 README 的“接真机缺口”）：

1. **感知**：`ball_state()` 现在返回仿真真值，真机要换成相机 + 球检测
2. **6 自由度逆解**：仿真里只有 3 个关节（yaw/pitch/伸缩），myCobot 是 6 轴
3. **可达尺寸**：仿真 reach = 0.90 m，实机 myCobot 280 只有 **0.28 m**

## 自检

```bash
python tests/check_hal.py     # 接口一致性 + 与直接调用 MuJoCo 的结果对齐
```
