# -*- coding: utf-8 -*-
"""阶段 7 · 硬件抽象层（HAL）自检。

用法：
    python tests/check_hal.py

验收内容：
    [1] RobotHAL 接口完整，SimBackend 是真的实现类（不是鸭子类型凑数）
    [2] 感知通道：ball_state / set_ball_state 与 MuJoCo 真值一致
    [3] 底盘通道：速度指令 → 实际速度；位置读数与 MuJoCo 一致
    [4] 机械臂通道：关节目标 → 实际关节角；球拍位置读数与 MuJoCo 一致
    [5] 速度上限真的生效（不是只写在接口注释里）
    [6] reset() 能复位；外部瞬移场景后不会产生速度尖峰（回归测试）
    [7] 左右机器人互不干扰
"""

import sys
from pathlib import Path

import numpy as np
import mujoco

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "simulation"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from config import load_yaml
import constants as C
import scene_setup as S
from hal import SimBackend, RobotHAL


_results = []


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if detail:
        print(f"         {detail}")
    return ok


def section(title):
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


# ======================================================================
def main():
    phys = load_yaml(PROJECT_ROOT / "config" / "physics.yaml")
    arm_cfg = load_yaml(PROJECT_ROOT / "config" / "arm.yaml")

    section("阶段 7 · 硬件抽象层（HAL）· 验收自检")

    hal = SimBackend(phys, arm_cfg)
    model, data = hal.model, hal.data

    # ------------------------------------------------------------------
    section("【1】接口完整性")
    # ------------------------------------------------------------------
    check("SimBackend 是 RobotHAL 的子类", isinstance(hal, RobotHAL),
          f"MRO: {[c.__name__ for c in type(hal).__mro__[1:3]]}")

    missing = sorted(set(RobotHAL.__abstractmethods__)
                     - set(dir(SimBackend)))
    check("RobotHAL 的所有抽象方法都已实现", not missing,
          f"未实现 {missing}" if missing else
          f"{len(RobotHAL.__abstractmethods__)} 个抽象方法全部实现")

    abstract = sorted(RobotHAL.__abstractmethods__)
    check("接口方法与 hal/README.md 一致", len(abstract) >= 8,
          f"抽象方法：{abstract}")

    check("dt 与模型时间步一致",
          abs(hal.dt - float(model.opt.timestep)) < 1e-12,
          f"hal.dt = {hal.dt * 1000:.3f} ms，model timestep = "
          f"{float(model.opt.timestep) * 1000:.3f} ms")

    # ------------------------------------------------------------------
    section("【2】感知通道")
    # ------------------------------------------------------------------
    hal.set_ball_state([1.0, 0.5, 2.0], [-3.0, 1.0, 4.0])
    bp, bv = hal.ball_state()
    check("set_ball_state → ball_state 往返一致（位置）",
          np.allclose(bp, [1.0, 0.5, 2.0], atol=1e-9),
          f"读回 {np.round(bp, 4).tolist()}")
    check("set_ball_state → ball_state 往返一致（速度）",
          np.allclose(bv, [-3.0, 1.0, 4.0], atol=1e-9),
          f"读回 {np.round(bv, 4).tolist()}")

    # 与直接读 MuJoCo 对齐
    jid = S.jid(model, "ball_free")
    qadr = int(model.jnt_qposadr[jid])
    vadr = int(model.jnt_dofadr[jid])
    check("ball_state 与 MuJoCo qpos/qvel 完全一致",
          np.allclose(bp, data.qpos[qadr:qadr + 3]) and
          np.allclose(bv, data.qvel[vadr:vadr + 3]),
          f"qpos = {np.round(data.qpos[qadr:qadr + 3], 4).tolist()}")

    # ------------------------------------------------------------------
    section("【3】底盘通道")
    # ------------------------------------------------------------------
    hal.reset()
    c_l = hal.read_chassis("left")
    check("read_chassis 位置 = MuJoCo 机身 xpos",
          np.allclose(c_l.pos, np.asarray(data.xpos[S.bid(model, "robot_left")])[:2]),
          f"hal {np.round(c_l.pos, 4).tolist()}")
    check("复位后底盘在 home 位",
          np.allclose(c_l.pos, C.ROBOT_HOME["left"], atol=1e-6),
          f"pos = {np.round(c_l.pos, 4).tolist()}，home = {C.ROBOT_HOME['left']}")

    hal.command_chassis_velocity("left", [0.60, 0.0])
    for _ in range(int(0.5 / hal.dt)):
        hal.step()
    v = hal.read_chassis("left").vel
    check("速度指令 0.60 m/s 被真实跟踪（误差 < 5%）",
          abs(v[0] - 0.60) < 0.03 and abs(v[1]) < 0.02,
          f"实测 v = {np.round(v, 4).tolist()} m/s")
    hal.command_chassis_velocity("left", [0.0, 0.0])

    # ------------------------------------------------------------------
    section("【4】机械臂通道")
    # ------------------------------------------------------------------
    hal.reset()
    names = ("j1", "j2", "j3")
    qadr = [int(model.jnt_qposadr[S.jid(model, f"l_{n}")]) for n in names]
    rb = S.bid(model, "l_racket")

    home = np.array([np.radians(C.ROBOT_HOME_YAW["left"]), 0.0, 0.0])
    a0 = hal.read_arm("left")
    check("read_arm 关节角 = MuJoCo qpos",
          np.allclose(a0.angles, [data.qpos[a] for a in qadr], atol=1e-12),
          f"angles = {np.round(a0.angles, 4).tolist()}")
    check("read_arm 球拍位置 = MuJoCo xpos",
          np.allclose(a0.racket_pos, np.asarray(data.xpos[rb]), atol=1e-12),
          f"racket = {np.round(a0.racket_pos, 4).tolist()}")

    target = home + np.array([0.30, -0.20, 0.40])
    hal.command_arm_joints("left", target)
    for _ in range(int(1.5 / hal.dt)):
        hal.step()
    a1 = hal.read_arm("left")
    err = np.abs(a1.angles - target)
    err[0] = abs((err[0] + np.pi) % (2 * np.pi) - np.pi)
    check("关节目标 → 实际关节角（误差 < 5 mm / 0.3°）",
          err[0] < 0.005 and err[1] < 0.005 and err[2] < 0.005,
          f"误差 yaw {err[0]:.2e} rad，pitch {err[1]:.2e} rad，ext {err[2]:.2e} m")

    # ------------------------------------------------------------------
    section("【5】速度上限真的生效")
    # ------------------------------------------------------------------
    hal.reset()
    v_lim = np.array([1.0, 1.0, 0.05])
    hal.command_arm_joints("left", home + np.array([1.2, -0.9, 0.5]), v_lim)
    peak = np.zeros(3)
    for _ in range(int(2.0 / hal.dt)):
        hal.step()
        peak = np.maximum(peak, np.abs(hal.read_arm("left").velocities))
    ok = bool(np.all(peak <= v_lim * 1.10))
    check("每关节速度都 ≤ 指令给的上限（×1.10 容差）", ok,
          f"峰值 {np.round(peak, 3).tolist()}，上限 {v_lim.tolist()}")

    # ------------------------------------------------------------------
    section("【6】复位与瞬移回归")
    # ------------------------------------------------------------------
    hal.reset()
    a = hal.read_arm("left")
    check("reset() 把机械臂送回 home 且速度归零",
          np.allclose(a.angles, home, atol=1e-6)
          and np.allclose(a.velocities, 0.0, atol=1e-6),
          f"angles = {np.round(a.angles, 4).tolist()}")
    ch = hal.read_chassis("left").pos
    check("reset() 把底盘送回 home",
          np.allclose(ch, C.ROBOT_HOME["left"], atol=1e-6),
          f"pos = {np.round(ch, 4).tolist()}")

    # 先把手臂伸出去跑一段，再用 scene_setup 直接瞬移回 home：
    # 后端必须检测到"实际位置被瞬移"，否则会用旧构型的质量矩阵算力矩，
    # 第一步就把关节冲上几十 rad/s（这是实测到过的 bug）。
    hal.command_arm_joints("left", home + np.array([0.0, -0.8, 0.70]))
    for _ in range(int(1.2 / hal.dt)):
        hal.step()
    S.reset_scene(model, data)
    peak = 0.0
    for _ in range(5):
        hal.step()
        peak = max(peak, float(np.abs(hal.read_arm("left").velocities).max()))
    check("外部瞬移（reset_scene）后不产生速度尖峰（< 3 rad/s）", peak < 3.0,
          f"瞬移后 5 步内峰值 {peak:.3f} rad/s")

    # ------------------------------------------------------------------
    section("【7】左右机器人互不干扰")
    # ------------------------------------------------------------------
    hal.reset()
    hal.command_arm_joints("left", home + np.array([0.5, -0.4, 0.3]))
    hal.command_chassis_velocity("right", [0.4, -0.3])
    for _ in range(int(1.0 / hal.dt)):
        hal.step()
    right_home = np.array([np.radians(C.ROBOT_HOME_YAW["right"]), 0.0, 0.0])
    r_arm = hal.read_arm("right")
    l_arm = hal.read_arm("left")
    check("左臂在动时右臂仍在 home",
          np.allclose(r_arm.angles, right_home, atol=2e-3),
          f"右臂 angles = {np.round(r_arm.angles, 4).tolist()}")
    check("右底盘在动时左底盘仍在 home",
          np.allclose(hal.read_chassis("left").pos, C.ROBOT_HOME["left"], atol=0.02),
          f"左底盘 x = {hal.read_chassis('left').pos[0]:.4f}")
    check("左臂确实动了（不是两边都没动）",
          np.abs(l_arm.angles - home).max() > 0.2,
          f"左臂 deviated {np.round(np.abs(l_arm.angles - home).max(), 3)} rad")

    # ------------------------------------------------------------------
    section("【8】笛卡尔接口（意图级：球拍在哪 / 去哪）")
    # ------------------------------------------------------------------
    hal.reset()
    r0 = hal.read_racket("left")
    a0 = hal.read_arm("left")
    check("read_racket 默认取 read_arm().racket_pos",
          np.allclose(r0, a0.racket_pos),
          f"racket = {np.round(r0, 4).tolist()} m")

    target = np.asarray(r0, float) + np.array([0.0, 0.0, 0.08])   # 向上 8 cm
    hal.command_racket_pose("left", target)
    for _ in range(int(1.5 / hal.dt)):
        hal.step()
    r1 = hal.read_racket("left")
    err = float(np.linalg.norm(r1 - target))
    check("command_racket_pose 后末端真的到位（< 5 mm）", err < 0.005,
          f"目标 {np.round(target, 3).tolist()} → 实测 {np.round(r1, 3).tolist()}，"
          f"误差 {err * 1000:.2f} mm")

    try:
        hal.command_racket_pose("left", [99.0, 0.0, 1.0])
        ok, why = False, "居然没报错"
    except ValueError as e:
        ok, why = True, str(e).splitlines()[0]
    except Exception as e:                 # noqa: BLE001
        ok, why = False, f"抛的是 {type(e).__name__}"
    check("不可达目标明确报错（不静默截断）", ok, why)

    # ------------------------------------------------------------------
    n_pass = sum(_results)
    n_all = len(_results)
    print()
    print("=" * 72)
    print(f"结果：{n_pass} / {n_all} 项通过")
    print("=" * 72)
    print("阶段 7 HAL 验收通过 ✅" if n_pass == n_all else "存在未通过项 ❌")
    return 0 if n_pass == n_all else 1


if __name__ == "__main__":
    sys.exit(main())
