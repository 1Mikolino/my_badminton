# -*- coding: utf-8 -*-
"""
阶段 1 · 双人对战场景 —— 验收自检脚本

用法：
    python tests/check_scene.py                # 只做结构自检
    python tests/check_scene.py --shot         # 额外离屏渲染 3 张截图（不需要窗口）
    python tests/check_scene.py --view         # 打开交互窗口看场景

验收内容：
    [1] 场景能加载，元素数量正常
    [2] 球场尺寸、白线
    [3] 球网位置与高度
    [4] 两个机器人的位置、关节构成
    [5] 底盘滑动范围 = chassis.yaml
    [6] 臂长 = arm.yaml
    [7] 球的 质量/半径 = physics.yaml
    [8] 执行器数量
"""

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "simulation"))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import mujoco

from config import load_yaml
import constants as C

XML_PATH = PROJECT_ROOT / "models" / "match_scene.xml"


# ============================ 迷你测试框架 ============================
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


# ============================ 工具 ============================
def jid(model, name):
    j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if j < 0:
        raise KeyError(f"找不到关节 {name}")
    return j


def bid(model, name):
    b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if b < 0:
        raise KeyError(f"找不到 body {name}")
    return b


def gid(model, name):
    g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    if g < 0:
        raise KeyError(f"找不到 geom {name}")
    return g


def set_joint(data, model, name, value):
    j = jid(model, name)
    data.qpos[model.jnt_qposadr[j]] = value


def set_ctrl(model, data, name, value):
    a = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    data.ctrl[a] = value


def reset_pose(model, data):
    """把机器人摆到 home 位置与初始姿态。

    ⚠️ 关键：位置执行器的 ctrl 必须同时设成目标角。
       否则 ctrl 默认是 0，而左机器人的初始 yaw 是 180°，
       执行器会拼命把关节拽回 0°，反作用力会把底盘推离原位。
    """
    mujoco.mj_resetData(model, data)
    for side, (x, y) in C.ROBOT_HOME.items():
        p = side[0]
        yaw = np.radians(C.ROBOT_HOME_YAW[side])
        set_joint(data, model, f"{p}_cx", 0.0)
        set_joint(data, model, f"{p}_cy", 0.0)
        set_joint(data, model, f"{p}_j1", yaw)
        set_joint(data, model, f"{p}_j2", 0.0)

        set_ctrl(model, data, f"{p}_cx_vel", 0.0)
        set_ctrl(model, data, f"{p}_cy_vel", 0.0)
        set_ctrl(model, data, f"{p}_j1_pos", yaw)
        set_ctrl(model, data, f"{p}_j2_pos", 0.0)
    mujoco.mj_forward(model, data)


def reset_ball(data, model, pos=(1.2, 0.0, 2.2), vel=(0.0, 0.0, 0.0)):
    bj = jid(model, "ball_free")
    adr = model.jnt_qposadr[bj]
    data.qpos[adr + 0:adr + 3] = pos
    data.qpos[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]
    vadr = model.jnt_dofadr[bj]
    data.qvel[vadr + 0:vadr + 3] = vel
    data.qvel[vadr + 3:vadr + 6] = 0.0


# ============================ 主流程 ============================
def main():
    phys = load_yaml(PROJECT_ROOT / "config" / "physics.yaml")
    chassis = load_yaml(PROJECT_ROOT / "config" / "chassis.yaml")
    arm = load_yaml(PROJECT_ROOT / "config" / "arm.yaml")
    prof = chassis["profiles"]["sponge"]

    section("阶段 1 · 双人对战场景 · 验收自检")
    print(f"  XML     : {XML_PATH}")
    print(f"  chassis : {prof}")
    print(f"  arm     : link_length={arm['link_length']} m, "
          f"max_angular_speed={arm['max_angular_speed']} rad/s")
    print(f"  ball    : mass={phys['mass']} kg, radius={phys['radius']} m")

    # ------------------------------------------------------------------
    section("【1】场景加载")
    # ------------------------------------------------------------------
    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    data = mujoco.MjData(model)
    reset_pose(model, data)
    reset_ball(data, model)
    mujoco.mj_forward(model, data)

    check("模型加载成功", model is not None,
          f"body={model.nbody}, geom={model.ngeom}, joint={model.njnt}, "
          f"actuator={model.nu}, camera={model.ncam}")
    check("物体数量合理", model.nbody >= 9 and model.ngeom >= 14 and model.nu == 10,
          f"body≥9 / geom≥14 / actuator=10")

    # ------------------------------------------------------------------
    section("【2】球场尺寸与白线")
    # ------------------------------------------------------------------
    fl = gid(model, "floor")
    check("地面存在且为大平面",
          model.geom_type[fl] == mujoco.mjtGeom.mjGEOM_PLANE,
          f"地面尺寸 = {np.round(model.geom_size[fl], 2).tolist()}")

    lines = [f"line_side_{s}" for s in ("pos", "neg")] + \
            [f"line_base_{s}" for s in ("pos", "neg")] + ["line_center"]
    ok_lines = True
    for name in lines:
        g = gid(model, name)
        if model.geom_contype[g] != 0 or model.geom_conaffinity[g] != 0:
            ok_lines = False
    check("5 条白线齐全且【不参与碰撞】（纯视觉）", ok_lines,
          f"检查了 {lines}")

    g = gid(model, "line_side_pos")
    check("边线位置与场地半宽一致",
          abs(abs(model.geom_pos[g][1]) - C.COURT_HALF_Y) < 1e-9,
          f"y = {model.geom_pos[g][1]:.3f} m（constants 里 {C.COURT_HALF_Y}）")
    g = gid(model, "line_base_pos")
    check("底线位置与场地半长一致",
          abs(abs(model.geom_pos[g][0]) - C.COURT_HALF_X) < 1e-9,
          f"x = {model.geom_pos[g][0]:.3f} m（constants 里 {C.COURT_HALF_X}）")

    # ------------------------------------------------------------------
    section("【3】球网")
    # ------------------------------------------------------------------
    pn = gid(model, "net_panel")
    top = model.geom_pos[pn][2] + model.geom_size[pn][2]
    check("球网位于场地中央 x = 0",
          abs(model.geom_pos[pn][0]) < 1e-9,
          f"net_panel x = {model.geom_pos[pn][0]:.4f}")
    check(f"网高 = {C.NET_HEIGHT} m",
          abs(top - C.NET_HEIGHT) < 1e-6,
          f"网面顶部 z = {top:.4f} m")
    check("网宽覆盖整个场地",
          abs(model.geom_size[pn][1] - C.COURT_HALF_Y) < 1e-6,
          f"网半宽 = {model.geom_size[pn][1]:.3f} m")

    # ------------------------------------------------------------------
    section("【4】两个机器人：位置与关节构成")
    # ------------------------------------------------------------------
    for side, (hx, hy) in C.ROBOT_HOME.items():
        b = bid(model, f"robot_{side}")
        pos = model.body_pos[b]
        check(f"{side} 机器人在 home 位置 ({hx}, {hy})",
              abs(pos[0] - hx) < 1e-9 and abs(pos[1] - hy) < 1e-9,
              f"body_pos = {np.round(pos, 3).tolist()}")

        prefix = side[0]
        nj = model.body_jntnum[b]
        check(f"{side} 机器人有 2 个底盘滑动关节",
              nj >= 2,
              f"#{prefix}_cx, #{prefix}_cy")

        # 关节类型：底盘 2 slide + yaw/pitch 2 hinge + 伸缩 1 slide
        types = []
        for nm in (f"{prefix}_cx", f"{prefix}_cy",
                   f"{prefix}_j1", f"{prefix}_j2", f"{prefix}_j3"):
            j = jid(model, nm)
            types.append(int(model.jnt_type[j]))
        SL = int(mujoco.mjtJoint.mjJNT_SLIDE)
        HG = int(mujoco.mjtJoint.mjJNT_HINGE)
        expect = [SL, SL, HG, HG, SL]
        check(f"{side} 关节构成正确（底盘2 slide + 臂2 hinge + 伸缩1 slide）",
              types == expect,
              f"jnt_type = {types}，期望 {expect}")

        # 滑动范围 = chassis.yaml
        jx = jid(model, f"{prefix}_cx")
        jy = jid(model, f"{prefix}_cy")
        rx = model.jnt_range[jx]
        ry = model.jnt_range[jy]
        check(f"{side} 底盘滑动范围与 chassis.yaml 一致",
              np.allclose(rx, prof["x_range"]) and np.allclose(ry, prof["y_range"]),
              f"x{np.round(rx, 2).tolist()} y{np.round(ry, 2).tolist()} "
              f"vs yaml x{prof['x_range']} y{prof['y_range']}")

    # ------------------------------------------------------------------
    section("【5】臂长（2DOF：1 根连杆 + yaw/pitch）")
    # ------------------------------------------------------------------
    for side in ("left", "right"):
        prefix = side[0]
        # 固定基段长度
        g = gid(model, f"{prefix}_base_link")
        base = 2.0 * model.geom_size[g][1]
        check(f"{side} 固定基段 = {arm['base_length']} m",
              abs(base - arm["base_length"]) < 1e-6,
              f"基段长度 = {base:.4f} m")
        # 伸缩行程
        j3 = jid(model, f"{prefix}_j3")
        stroke = float(model.jnt_range[j3][1] - model.jnt_range[j3][0])
        want_stroke = arm["link_length"] - arm["base_length"]
        check(f"{side} 伸缩行程 = {want_stroke} m",
              abs(stroke - want_stroke) < 1e-6,
              f"行程 = {stroke:.4f} m")
        # 最大可达 = 基段 + 行程
        check(f"{side} 最大可达距离 = {arm['link_length']} m",
              abs(base + stroke - arm["link_length"]) < 1e-6,
              f"{base:.2f} + {stroke:.2f} = {base + stroke:.2f} m")

        g = gid(model, f"{prefix}_racket_head")
        racket_mass = float(model.body_mass[bid(model, f"{prefix}_racket")])
        check(f"{side} 有球拍且质量 ≤ 250 g（实机负载）",
              model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER
              and racket_mass <= 0.25,
              f"拍面半径 {model.geom_size[g][0]:.3f} m，质量 {racket_mass * 1000:.0f} g")

    # 肩关节高度
    b = bid(model, "l_pitch")
    chain_z = model.body_pos[bid(model, "l_yaw")][2] + model.body_pos[b][2]
    check(f"肩关节高度 = {C.SHOULDER_HEIGHT} m（与 constants 一致）",
          abs(chain_z - C.SHOULDER_HEIGHT) < 1e-9,
          f"yaw 高度 {model.body_pos[bid(model,'l_yaw')][2]:.2f} + "
          f"pitch 偏移 {model.body_pos[b][2]:.2f} = {chain_z:.2f} m")

    # ------------------------------------------------------------------
    section("【6】羽毛球参数")
    # ------------------------------------------------------------------
    bb = bid(model, "shuttlecock")
    bg = gid(model, "ball")
    check("球质量与 physics.yaml 一致",
          abs(model.body_mass[bb] - phys["mass"]) < 1e-12,
          f"{model.body_mass[bb]} kg vs {phys['mass']} kg")
    check("球半径与 physics.yaml 一致",
          abs(model.geom_size[bg][0] - phys["radius"]) < 1e-12,
          f"{model.geom_size[bg][0]} m vs {phys['radius']} m")
    check("球是自由刚体（freejoint）",
          int(model.jnt_type[jid(model, "ball_free")]) == int(mujoco.mjtJoint.mjJNT_FREE))

    # ------------------------------------------------------------------
    section("【7】执行器")
    # ------------------------------------------------------------------
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
             for i in range(model.nu)]
    print(f"  actuators: {names}")
    check("4 个底盘执行器 + 6 个机械臂执行器（每臂 3 关节）",
          model.nu == 10
          and sum(n.endswith("_vel") for n in names) == 4
          and sum(n.endswith("_tau") for n in names) == 6)

    # ------------------------------------------------------------------
    section("【8】初始姿态")
    # ------------------------------------------------------------------
    print(f"  左机器人 yaw = {np.degrees(data.qpos[model.jnt_qposadr[jid(model,'l_j1')]]):.1f}°")
    print(f"  右机器人 yaw = {np.degrees(data.qpos[model.jnt_qposadr[jid(model,'r_j1')]]):.1f}°")

    # 两臂末端的世界坐标
    for side in ("left", "right"):
        b = bid(model, f"{side[0]}_racket")
        p = data.xpos[b]
        home_x, home_y = C.ROBOT_HOME[side]
        toward_net = abs(p[0]) < abs(home_x)        # 比底盘更靠近网 = 朝向网
        check(f"{side} 机器人的球拍【朝向球网】",
              toward_net,
              f"球拍 x = {p[0]:.3f} m，底盘 home x = {home_x}，网在 x = 0")

    bj = jid(model, "ball_free")
    adr = model.jnt_qposadr[bj]
    ball_pos = data.qpos[adr:adr + 3]
    check("球在场地内、且在地面之上",
          C.on_court(ball_pos[0], ball_pos[1]) and ball_pos[2] > 0.5,
          f"球位置 = {np.round(ball_pos, 2).tolist()}")

    # ------------------------------------------------------------------
    section("【9】稳定性：空跑 1 秒不能炸、机器人不能自己漂")
    # ------------------------------------------------------------------
    reset_pose(model, data)
    reset_ball(data, model, pos=(5.0, 2.0, 2.0))     # 球放远处，别砸到机器人
    mujoco.mj_forward(model, data)
    p0 = {s: data.xpos[bid(model, f"robot_{s}")].copy() for s in ("left", "right")}

    for _ in range(125):                             # 125 × 0.008 = 1.0 s
        mujoco.mj_step(model, data)

    ok_finite = bool(np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)))
    check("空跑 1 s 后状态全部有限（无 NaN/Inf）", ok_finite)

    drift = {s: float(np.linalg.norm(data.xpos[bid(model, f"robot_{s}")] - p0[s]))
             for s in ("left", "right")}
    check("机器人底盘没有自己漂走（漂移 < 1 cm）",
          all(d < 0.01 for d in drift.values()),
          f"左 {drift['left'] * 1000:.3f} mm，右 {drift['right'] * 1000:.3f} mm")

    # 球应正常下落（受重力）而不是穿地或悬空
    bj = jid(model, "ball_free")
    adr = model.jnt_qposadr[bj]
    check("球受重力正常下落（1 s 后高度明显降低）",
          data.qpos[adr + 2] < 2.0 - 1.0,
          f"球 z: 2.00 → {data.qpos[adr + 2]:.3f} m")

    # 复位，方便后面的截图/窗口显示初始姿态
    reset_pose(model, data)
    reset_ball(data, model)
    mujoco.mj_forward(model, data)

    # ------------------------------------------------------------------
    if "--shot" in sys.argv:
        section("离屏渲染截图（不需要窗口）")
        render_shots(model, data)

    if "--view" in sys.argv:
        section("打开交互窗口")
        run_viewer(model, data)

    # ------------------------------------------------------------------
    n_pass = sum(_results)
    n_all = len(_results)
    print()
    print("=" * 72)
    print(f"结果：{n_pass} / {n_all} 项通过")
    print("=" * 72)
    print("阶段 1 场景验收通过 ✅" if n_pass == n_all else "存在未通过项 ❌")
    if "--view" not in sys.argv and "--shot" not in sys.argv:
        print("提示：加 --view 看窗口，或加 --shot 离屏出图")
    return 0 if n_pass == n_all else 1


# ============================ 离屏渲染 ============================
def render_shots(model, data):
    """用 MuJoCo 的离屏渲染器出 3 张图（不需要显示器/窗口）。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (未安装 matplotlib，跳过)")
        return

    try:
        renderer = mujoco.Renderer(model, height=720, width=1280)
    except Exception as e:
        print(f"  ⚠ 离屏渲染不可用（可能是 OpenGL 环境问题）：{e}")
        return

    outs = []
    for cam in (C.CAMERA_ISO, C.CAMERA_SIDE, C.CAMERA_TOP):
        try:
            renderer.update_scene(data, camera=cam)
            pixels = renderer.render()
        except Exception as e:
            print(f"  ⚠ 相机 {cam} 渲染失败：{e}")
            continue
        out = PROJECT_ROOT / "tests" / f"scene_{cam.replace('cam_', '')}.png"
        plt.imsave(out, pixels)
        outs.append(out)
        print(f"  已保存: {out}")
    renderer.close()

    # 拼成一张对比图
    if len(outs) >= 2:
        fig, axes = plt.subplots(len(outs), 1, figsize=(10, 5.6 * len(outs)))
        if len(outs) == 1:
            axes = [axes]
        for ax, p in zip(axes, outs):
            ax.imshow(plt.imread(p))
            ax.set_title(p.stem, fontsize=11)
            ax.axis("off")
        fig.tight_layout()
        combo = PROJECT_ROOT / "tests" / "scene_overview.png"
        fig.savefig(combo, dpi=110, bbox_inches="tight")
        plt.close(fig)
        print(f"  合成图已保存: {combo}")


# ============================ 交互窗口 ============================
def run_viewer(model, data):
    import mujoco.viewer

    print("  打开窗口中……（关闭即退出）")
    print("  左键拖动=旋转  右键拖动=平移  滚轮=缩放  Space=暂停  H=帮助")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:] = [0.0, 0.0, 1.0]
        viewer.cam.distance = 16.0
        viewer.cam.azimuth = 140.0
        viewer.cam.elevation = -25.0
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()


if __name__ == "__main__":
    sys.exit(main())
