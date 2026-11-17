# 硬件抽象层（HAL）

算法层唯一依赖的硬件接口。替换后端 = 从仿真切到真机，**算法层零改动**。

```
算法层（agent / hit_plan / estimator / return_shot）
        │
        ▼
   RobotHAL（本目录 base.py 定义的接口）
        │
   ┌────┴──────┐
   ▼           ▼
SimBackend   RealBackend
(MuJoCo，完整) (myCobot 280，骨架 + 只读通道，运动被安全闸门挡着)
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

## RealBackend 现状：哪些做了、哪些故意没做

连接参数在 `config/hardware.yaml`（`port: COM3`、`baud: 115200`、`ctrl_hz: 50`）。

**已经能用的（只读，不会让机械臂动）：**

| 能力 | 接口 |
|---|---|
| 打开/关闭串口、保持 50 Hz 节拍 | `RealBackend(cfg)` / `step()` / `close()` |
| 读 6 轴原始角度（度）、编码器、夹爪、上电状态 | `read_arm_raw(side, full=True)` |
| 读上电状态、夹爪角度 | `is_power_on()` / `read_gripper()` |

**故意没做、一律明确报错的：**

| 通道 | 现状 | 为什么这样处理 |
|---|---|---|
| `read_arm()` | `NotImplementedError` | 6 轴 → 3 自由度 `[yaw, pitch, ext]` 还没标定；返回假位姿比报错危险得多 |
| `command_arm_joints()` / `reset()` | `MotionNotAllowed`（闸门） | `allow_motion: false` 时**在碰硬件之前**就抛异常，一个字节都不发 |
| `ball_state()` | `NotConnected` | 视觉没接；构造时传 `camera=回调` 即可接入 |
| `read_chassis()` / `command_chassis_velocity()` | `NotConnected` | 没有底盘硬件，只有一台固定安装的机械臂 |

打开 `allow_motion: true` 之前必须先完成：① 零位校准 ② 6 轴逆解 + 3→6 轴映射 ③ 确认净空。
即使打开了闸门，`command_arm_joints()` 也仍然是 `NotImplementedError` —— 闸门只是"允许动"，
不代表"知道怎么动"。

**还需要自己写的就是这三件事**（对应项目 README 的“接真机缺口”）：

1. **感知**：把相机 + 球检测包成 `camera=...` 回调传给构造函数；
2. **6 自由度逆解**：`[yaw, pitch, ext]` → 6 个关节角（myCobot 280 没有移动副，
   `ext` 得用姿态或"够不够得到"来折算，这是最需要想清楚的一步）；
3. **可达尺寸**：仿真 reach = 0.90 m，实机只有 **0.28 m**，`arm.yaml` 的 `link_length` 要换。

真机 `send_angles(angles, speed)` 的 `speed` 换算等写到那一步时再定（pymycobot 的 speed 是 0~100，
不是 rad/s，需要标定对应关系）。

## 实测到的真机（2026.11.17 探测，全部只读查询，没让机械臂动）

| 项 | 值 | 怎么得到的 |
|---|---|---|
| 串口 | `COM3` — CH9102 USB 转串口，序列号 `56E3004932` | `[System.IO.Ports.SerialPort]::GetPortNames()` / 设备管理器 |
| 波特率 | **115200** | 115200 / 1000000 / 230400 / 57600 逐档试，只有 115200 有应答 |
| 型号 | **myCobot 280 系（M5 版）** | 6 关节；`0x09 get_atom_version` / `0x19 get_robot_status`（320 专属）**无应答**，而 `is_free_mode` / `get_transponder_mode`（280 专属）有应答 |
| 上电状态 | 已上电（`is_power_on = 1`） | pymycobot |
| 末端 | 力控夹爪 id 8，当前 90°，未运动 | `is_torque_gripper` / `get_gripper_value` |
| 当前位姿 | 关节 (36.29, 137.02, −8.34, −41.74, −63.36, 0.08)°，坐标 (−118.9, −216.5, 14.9) mm | `get_angles` / `get_coords` |
| 固件 | `get_modify_version = 1`，system version 0 | 原帧 `0x01` / `0x03` |

⚠ **注意（曾误判，已更正）：**

1. ~~J2 报 137° 超出 myCobot 280 公开的 −135°~90°，说明没校准~~ ——
   **这条是错的**。pymycobot 4.0.7 的权威限位表里 J2 是 **±140°**，
   所以 137° 是合法姿态；那台一直是校准好的，只是被折着。
   （教训：不要拿记忆里的规格表当判据，去读库里的 `RobotLimit`。）
2. 早期读到 `z ≈ 15 mm`（贴着桌面）是真的；现在已摆到竖直零位，`z = 413.3 mm`。

## 校准状态（2026.11.17 判定：默认已校准，未写入任何零点）

**判定方法**：断电让手臂变软 → 手动把每个关节两端的**半圆标记**对齐（两半圆对齐 = 该关节 0°）
→ 上电原地锁住 → 读角度。

| 关节 | 对标记时的读数 | 结论 |
|---|---|---|
| J1 | +2.90° | 与标记一致（≤3°，属手工对准精度） |
| J2 | +0.17° | 与标记一致 |
| J3 | −1.05° | 与标记一致 |
| J4 | −1.23° | 与标记一致 |
| J5 | 109.59° | **未对标记**，零点未验证 |
| J6 | 71.19° | **未对标记**，零点未验证 |

**结论：J1–J4 视为已校准，不做任何 `set_servo_calibration` 写入。**

为什么不写：这台是别人用过的，J1–J4 对到标记后读数就落在 0 附近，说明已有的校准与标记一致；
再写一遍只会把手工对准的误差（≤3°）固化进去，而且**原偏移量未知、覆盖后无法还原**。
（工具里 `--save-zero` 对"读数已接近 0"的关节会给出不该重写的告警。）

J5/J6 没用标记验证过，但不影响当前阶段：**J4/J5/J6 只改变夹爪/球拍朝向，不改变末端位置**，
位置链是 J1/J2/J3。将来真要用球拍朝向时，把 J5/J6 对到标记后跑
`python tools/calibrate_real.py --save-zero --joints 5,6`。

⚠ **残余误差**：标记对准精度 ≤3°，对应 0.3 m 臂展上约 **15 mm** 的末端位置误差。
要更紧就得靠外部测量（例如把末端点到一个已知坐标点）反推，而不是靠眼睛对标记。

### ⚠ 上电后的屏幕模式是前置条件（软件检测不到）

实测（2026.11.17，用户发现）：M5Stack 屏幕菜单里必须选中 **USB UART** 并按 OK，
等屏幕上的 **Atom 状态变成 `ok`**，舵机才会锁住关节；不选的话关节是软的（能掰动），
PC 也没法通过 USB 控制。

由此带来的三条：

1. **不能只凭软件判断"舵机有没有使能"**：`is_power_on` 可能返回 1，但舵机并未真正锁住。
   所以每次操作前先看一眼屏幕：**USB UART 已选中 + Atom 显示 ok**。
2. **校准流程要多这一步**：
   断电摆姿态 → 上电 → 屏幕选 USB UART / 按 OK / 等 Atom ok
   → 此时舵机**锁在当前姿态**（不会自己回零）→ 再跑 `--status` / `--save-zero`。
3. **切换这个模式时舵机会瞬时释放再锁定**，手臂会掉一下。切换前先托住，别在它头部有障碍时切。

### 固件自带的正逆解不可用（2026.11.17 实测）

| 接口 | 结果 |
|---|---|
| `get_coords()` | ✅ 有效，随姿态变化（折姿态 `[-119,-217,15]` → 竖直 `[-0.7,-20.1,413.3]`） |
| `angles_to_coords(angles)` | ❌ 传全 0 与传当前角度返回**完全相同**的值 → 固件没真的做 FK，只是回当前坐标 |
| `solve_inv_kinematics(coords, angles)` | ❌ 返回 `-1`（无应答，该固件不支持这条指令） |

**结论：运动学要自己实现。** `get_coords()` 可以当"末端位置真值"用来标定/验证自研 FK。

### 但笛卡尔指令 `send_coords` 是**可用**的（同一天实测）

| 接口 | 结果 |
|---|---|
| `send_coords(coords, speed, mode)` | ✅ 末端真的动了（下移 10 mm 实测生效）→ **不需要自研 6 轴逆解** |
| `solve_inv_kinematics(coords, angles)` | ❌ 返回 `-1` |
| `angles_to_coords(angles)` | ❌ 忽略入参，返回当前坐标 |

两个必须记住的坑：

1. **本机零位 `z = 413.3 mm`，比 pymycobot 的 coord 上限 `412.67 mm` 还高 0.63 mm**。
   所以 `send_coords` **回不到零位姿态**（客户端校验在发送前就拒了），
   回位必须用 `send_angles`。实测就是这么崩的：`MyCobot280DataException: ... received 413.3,
   but coord should be -70 ~ 412.67`。
2. 权威限位（pymycobot 的 `RobotLimit()['MyCobot280']`）已抄进 `config/hardware.yaml`，
   `command_racket_pose()` 会**先做软限位检查（各轴留 5 mm 余量）再发送**，
   越界直接 `ValueError`、一条指令都不发（有替身单测覆盖）。

**零位实测锚点**（J1–J4 对半圆标记，J5/J6 任意）：

```
angles ≈ [2.5, −1.5, −1.1, −1.4, 108, 97]°   （J1–J4 ≈ 0，竖直姿态）
coords = [−0.7, −20.1, 413.3] mm
```

→ 竖直姿态下末端高 **413 mm**；肩关节约在底座上方 **131 mm**，
故「肩到末端」≈ **282 mm**，与型号 myCobot **280** 吻合。

## 自检

```bash
python tests/check_hal.py     # 仿真后端：接口一致性 + 与直接调用 MuJoCo 的结果对齐（20 项）
python tests/check_real.py    # 真机后端：只读自检（24 项；没接机械臂自动 SKIP，退出码仍为 0）
```

`check_real.py` 里最关键的一项是**闸门 tripwire**：把 `_mc` 换成一个"一碰就记录"的替身，
然后调用 `command_arm_joints()` / `reset()`，断言异常被抛出**并且替身一次都没被访问** ——
即"拦下时真的一个字节都没发给机械臂"。这比只断言异常类型强得多。
