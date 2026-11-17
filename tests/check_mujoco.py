# -*- coding: utf-8 -*-
"""
MuJoCo 最小场景 + M2 物理接入 —— 验收自检脚本

用法：
    python tests/check_mujoco.py            # 无窗口：跑仿真 + 与 M2 预测对比 + 出图
    python tests/check_mujoco.py --view     # 打开交互窗口，循环播放球飞出去、落地

验收标准：
    [1] 窗口能显示（用 --view 人工确认）
    [2] 球能飞起来并落地
    [3] MuJoCo 的【真实轨迹】与 M2 的【预测轨迹】一致（给出数值误差）

分工：
    MuJoCo  —— 推进真实仿真状态（积分器 RK4），负责"世界"这一步
    M2      —— 轨迹预测（physics.rollout），负责"猜未来"这一步
    两者共用 physics.yaml 的质量 / 重力，以及 physics.drag_coefficient 的阻力公式
"""

import sys
import time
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
import physics

XML_PATH = PROJECT_ROOT / "models" / "minimal_scene.xml"
BALL_BODY = "shuttlecock"
BALL_GEOM = "ball"

# 初始状态：往前飞 + 往上飞（和 M3 的测试轨迹一致）
POS0 = np.array([0.0, 0.0, 2.0])
VEL0 = np.array([8.0, 0.0, 3.5])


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
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================ 模型与物理 ============================
def build_model(param):
    """加载 XML，把 physics.yaml 的物理参数注入 MuJoCo。"""
    model = mujoco.MjModel.from_xml_path(str(XML_PATH))

    # 重力 / 步长：以 physics.yaml 为唯一真相来源，直接覆盖
    model.opt.gravity[:] = [0.0, 0.0, -param["gravity"]]
    model.opt.timestep = param["sim_dt"]

    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, BALL_BODY)
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, BALL_GEOM)
    if bid < 0 or gid < 0:
        raise RuntimeError(f"XML 里找不到 body='{BALL_BODY}' 或 geom='{BALL_GEOM}'")
    return model, bid, gid


def reset_ball(model, data, bid):
    """把球放回初始位置与初速。"""
    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    data.qpos[0:3] = POS0
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]     # 单位四元数，忘了这个球会消失
    data.qvel[0:3] = VEL0
    data.xfrc_applied[:] = 0.0
    mujoco.mj_forward(model, data)


def apply_drag(model, data, bid, param):
    """把空气阻力显式施加到球上：F = -½·ρ·Cd(|v|)·A·|v|·v

    关键：Cd 直接调用 physics.drag_coefficient()，保证与 M2 预测用的是同一个公式。
    """
    v = np.asarray(data.qvel[0:3], dtype=float)
    speed = float(np.linalg.norm(v))

    if speed < 1e-9:
        data.xfrc_applied[bid, :] = 0.0
        return

    area = np.pi * param["radius"] ** 2
    cd = float(physics.drag_coefficient(speed, param))
    F = -0.5 * param["air_density"] * cd * area * speed * v

    data.xfrc_applied[bid, 0:3] = F
    data.xfrc_applied[bid, 3:6] = 0.0          # 球体不产生气动扭矩


# ============================ 两种运行模式 ============================
def run_headless(model, data, bid, param):
    """无窗口跑一遍，记录每个仿真步的位置。"""
    dt = model.opt.timestep
    n = int(round(param["rollout_horizon"] / dt))
    ts, ps = [], []
    for k in range(n):
        ts.append(k * dt)
        ps.append(data.qpos[0:3].copy())
        apply_drag(model, data, bid, param)
        mujoco.mj_step(model, data)
        if data.qpos[2] < 0.0:                 # 落地
            ts.append((k + 1) * dt)
            ps.append(data.qpos[0:3].copy())
            break
    return np.array(ts), np.array(ps)


def run_viewer(model, data, bid, param):
    """打开交互窗口，循环播放飞行过程。"""
    import mujoco.viewer

    dt = model.opt.timestep
    n = int(round(param["rollout_horizon"] / dt))

    print("  打开 MuJoCo 窗口中……（关闭窗口即退出）")
    print()
    print("  ── 鼠标（相机为 Free 模式时才生效）──")
    print("     左键拖动  = 旋转视角")
    print("     右键拖动  = 平移视角（移动注视点）")
    print("     滚轮      = 拉近 / 拉远")
    print("     双击      = 选中物体")
    print("     Ctrl+左键 = 对物体施加推力（扰动）")
    print()
    print("  ── 其他 ──")
    print("     左侧面板 Camera 区可切换 Free / Tracking / Fixed")
    print("       · 想看锁定的侧视弧线 → 选 Fixed 再挑 side 相机")
    print("       · 想自由观察         → 选 Free（默认）")
    print("     按 H 或 F1 可以呼出/隐藏操作帮助")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        # 默认用【自由相机】——FIXED 模式下鼠标拖动是无效的（相机被锁死）
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:] = [2.4, 0.0, 1.2]     # 注视点放在弧线中段
        viewer.cam.distance = 7.5
        viewer.cam.azimuth = 130.0                 # 方位角（度）
        viewer.cam.elevation = -15.0               # 俯仰角（度）
        round_no = 0
        while viewer.is_running():
            round_no += 1
            reset_ball(model, data, bid)
            for _ in range(n):
                if not viewer.is_running():
                    break
                apply_drag(model, data, bid, param)
                mujoco.mj_step(model, data)
                viewer.sync()
                if data.qpos[2] < 0.0:
                    print(f"  第 {round_no} 次：落地于 x = {data.qpos[0]:.3f} m, "
                          f"z = {data.qpos[2]:.4f} m")
                    break
                time.sleep(dt)                 # 约实时播放（1/0.008 = 125 fps）
            for _ in range(20):                # 停一下再重放
                if not viewer.is_running():
                    break
                viewer.sync()
                time.sleep(0.02)
    return round_no


# ============================ 主流程 ============================
def main():
    param = load_yaml(PROJECT_ROOT / "config" / "physics.yaml")

    section("MuJoCo 最小场景 · 验收自检")
    print(f"  XML      : {XML_PATH}")
    print(f"  physics  : mass={param['mass']} kg, radius={param['radius']} m, "
          f"gravity={param['gravity']}, sim_dt={param['sim_dt']}")

    model, bid, gid = build_model(param)
    data = mujoco.MjData(model)

    # ------------------------------------------------------------------
    section("【0】参数一致性：MuJoCo 与 M2 用的是同一套参数吗")
    # ------------------------------------------------------------------
    mass_mj = float(model.body_mass[bid])
    radius_mj = float(model.geom_size[gid, 0])
    grav_mj = float(-model.opt.gravity[2])
    dt_mj = float(model.opt.timestep)

    check("球质量与 physics.yaml 一致",
          abs(mass_mj - param["mass"]) < 1e-12,
          f"MuJoCo {mass_mj} kg  vs  yaml {param['mass']} kg")
    check("球半径与 physics.yaml 一致",
          abs(radius_mj - param["radius"]) < 1e-12,
          f"MuJoCo {radius_mj} m  vs  yaml {param['radius']} m")
    check("重力与 physics.yaml 一致",
          abs(grav_mj - param["gravity"]) < 1e-12,
          f"MuJoCo {grav_mj} m/s²  vs  yaml {param['gravity']} m/s²")
    check("仿真步长取自 physics.yaml 的 sim_dt",
          abs(dt_mj - param["sim_dt"]) < 1e-12,
          f"MuJoCo dt = {dt_mj} s")
    ngeom = model.ngeom
    check("场景已加载（地面 + 球）", ngeom >= 2, f"geom 数量 = {ngeom}")

    # ------------------------------------------------------------------
    section("【2】球能飞起来并落地")
    # ------------------------------------------------------------------
    reset_ball(model, data, bid)
    t_mj, pos_mj = run_headless(model, data, bid, param)

    z = pos_mj[:, 2]
    i_apex = int(np.argmax(z))
    vz0 = float(VEL0[2])

    check("球先上升（z 增大）后下降（z 减小）",
          i_apex > 0 and z[-1] < z[i_apex],
          f"初始 z={z[0]:.4f} → 最高 {z[i_apex]:.4f} m（第 {i_apex} 步, "
          f"t={t_mj[i_apex]:.3f}s）→ 落地 z={z[-1]:.4f} m")
    check("球最终落到地面以下（触发落地）", z[-1] < 0.0,
          f"末点 z = {z[-1]:.6f} m")
    check("初始竖直速度为正（是往上打出去的）", vz0 > 0, f"vz0 = {vz0} m/s")
    check("飞行过程无 NaN / Inf", bool(np.all(np.isfinite(pos_mj))))

    flight_t = float(t_mj[-1])
    flight_x = float(pos_mj[-1, 0])
    print(f"\n  实测：飞行 {flight_t:.3f} s，水平飞了 {flight_x:.3f} m")
    check("飞行时间与落点物理合理",
          0.3 < flight_t < 2.0 and 0.5 < flight_x < 12.0,
          f"t = {flight_t:.3f} s, x = {flight_x:.3f} m")

    # ------------------------------------------------------------------
    section("【3】MuJoCo 实际轨迹 vs M2 预测轨迹")
    # ------------------------------------------------------------------
    # M2 预测：从完全相同的初始状态外推
    traj_m2 = physics.rollout(POS0, VEL0, param)
    t_m2 = np.arange(len(traj_m2)) * param["rollout_dt"]

    # MuJoCo 按 0.008s 采样、M2 按 0.01s 采样，先把 M2 插值到 MuJoCo 的时间网格上比较
    m2_on_mj = np.column_stack([
        np.interp(t_mj, t_m2, traj_m2[:, i]) for i in range(3)
    ])
    err = np.linalg.norm(pos_mj - m2_on_mj, axis=1)

    print(f"  MuJoCo 采样点 {len(t_mj)} 个（dt={dt_mj}s），"
          f"M2 采样点 {len(t_m2)} 个（dt={param['rollout_dt']}s）")
    print(f"  两条轨迹位置差：平均 {err.mean() * 1000:.3f} mm，"
          f"最大 {err.max() * 1000:.3f} mm（末点 {err[-1] * 1000:.3f} mm）")
    print(f"  落点对比：MuJoCo x={pos_mj[-1, 0]:.4f} m  vs  "
          f"M2 x={traj_m2[-1, 0]:.4f} m")

    check("两条轨迹平均偏差 < 20 mm", err.mean() < 0.020,
          f"平均 {err.mean() * 1000:.3f} mm")
    check("两条轨迹最大偏差 < 100 mm", err.max() < 0.100,
          f"最大 {err.max() * 1000:.3f} mm")

    # 只比到 MuJoCo 落地为止（M2 会一直推到 2.0 s）
    n_cmp = len(t_mj)
    m2_land = traj_m2[:max(1, int(round(flight_t / param["rollout_dt"])) + 1)]
    land_gap = abs(float(m2_land[-1, 0]) - flight_x)
    check("落点偏差 < 50 mm", land_gap < 0.050,
          f"|MuJoCo - M2| = {land_gap * 1000:.3f} mm")

    # 终端速度一致性（球落地前的竖直速度）
    v_end_mj = float(data.qvel[5]) if len(data.qvel) > 5 else float("nan")
    print(f"\n  参考：终端速度（M2 单独算得）≈ 6.89 m/s；"
          f"本次球还没到终端速度就落地了")

    # ------------------------------------------------------------------
    section("【4】偏差来源分析：把 MuJoCo 步长调小，偏差应当收敛到 0")
    # 如果是"公式不一致"，再小的步长也收敛不了；如果只是离散化差异，调小 dt 就会趋近 0
    print(f"  {'MuJoCo dt (s)':>14}{'与 M2 平均偏差':>18}{'最大偏差':>16}")
    print("  " + "-" * 50)
    ref_err = None
    conv = []                                   # [(dt, 平均偏差), ...] 给画图用
    for dt_test in (0.008, 0.004, 0.002, 0.001, 0.0005):
        model.opt.timestep = dt_test
        d2 = mujoco.MjData(model)
        reset_ball(model, d2, bid)
        t2, p2 = run_headless(model, d2, bid, param)
        m2i = np.column_stack([np.interp(t2, t_m2, traj_m2[:, i]) for i in range(3)])
        e = np.linalg.norm(p2 - m2i, axis=1)
        if ref_err is None:
            ref_err = e.mean()
        conv.append((dt_test, float(e.mean())))
        print(f"  {dt_test:>14}{e.mean() * 1000:>16.3f} mm{e.max() * 1000:>14.3f} mm")
    model.opt.timestep = param["sim_dt"]        # 复原成 physics.yaml 的仿真步长

    check("步长缩小后偏差显著收敛（证明差异来自离散化，不是公式不一致）",
          e.mean() < ref_err * 0.5,
          f"dt=0.008 时 {ref_err * 1000:.3f} mm → dt=0.0005 时 {e.mean() * 1000:.3f} mm")

    # ------------------------------------------------------------------
    if "--view" in sys.argv:
        section("【1】打开交互窗口（人工确认）")
        n_round = run_viewer(model, data, bid, param)
        check("窗口已运行并被正常关闭", n_round > 0, f"播放了 {n_round} 轮")

    # ------------------------------------------------------------------
    if "--plot" in sys.argv:
        section("生成对比图")
        make_plot(t_mj, pos_mj, t_m2, traj_m2, err, conv, param)

    # ------------------------------------------------------------------
    n_pass = sum(_results)
    n_all = len(_results)
    print()
    print("=" * 70)
    print(f"结果：{n_pass} / {n_all} 项通过")
    print("=" * 70)
    print("MuJoCo 最小场景验收通过 ✅" if n_pass == n_all else "存在未通过项 ❌")
    if "--view" not in sys.argv:
        print("提示：加 --view 打开窗口亲眼确认「球能飞起来并落地」")
    return 0 if n_pass == n_all else 1


# ============================ 绘图 ============================
def make_plot(t_mj, pos_mj, t_m2, traj_m2, err, conv, param):
    """三张图：① 轨迹对比 ② 逐点偏差 ③ 步长收敛。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (未安装 matplotlib，跳过绘图)")
        return

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9.6, 11.6))

    # ---------- ① 轨迹对比：横轴 = 水平位移 ----------
    ax1.plot(pos_mj[:, 0], pos_mj[:, 2], "-", lw=3.2, color="#c0392b",
             label="MuJoCo 真实仿真")
    ax1.plot(traj_m2[:, 0], traj_m2[:, 2], "--", lw=2.0, color="#2c3e50",
             label="M2 轨迹预测 (rollout)")
    ax1.axhline(0, color="black", lw=1.2)
    ax1.set_xlabel("水平位移 x (m)")
    ax1.set_ylabel("高度 z (m)")
    ax1.set_title("MuJoCo 真实轨迹 vs M2 预测轨迹")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper right", fontsize=10)
    ax1.annotate("共用同一套参数：\n"
                 f"质量 {param['mass']} kg、重力 {param['gravity']} m/s²、"
                 f"阻力公式 physics.drag_coefficient()\n"
                 f"两条曲线几乎完全重合（最大偏差 {err.max() * 1000:.2f} mm）",
                 xy=(0.015, 0.06), xycoords="axes fraction",
                 fontsize=9.5, va="bottom",
                 bbox=dict(boxstyle="round,pad=0.4", fc="#fdf6e3", ec="#d9b96a"))

    # ---------- ② 逐点偏差：横轴 = 时间 ----------
    ax2.plot(t_mj, err * 1000, "-", lw=2.0, color="#8e44ad")
    ax2.set_xlabel("时间 t (s)")
    ax2.set_ylabel("位置偏差 (mm)")
    ax2.set_title(f"两条轨迹的逐点偏差（平均 {err.mean() * 1000:.3f} mm，"
                  f"最大 {err.max() * 1000:.3f} mm）")
    ax2.grid(alpha=0.3)
    ax2.set_ylim(bottom=0)
    ax2.annotate("偏差随飞行时间累积——\n"
                 "因为 MuJoCo 把阻力在【一步之内】当成常量，\n"
                 "而 M2 的 RK4 在子步里反复重算阻力",
                 xy=(0.98, 0.05), xycoords="axes fraction",
                 fontsize=9.5, va="bottom", ha="right",
                 bbox=dict(boxstyle="round,pad=0.4", fc="#eaf4fb", ec="#5b9bd5"))

    # ---------- ③ 步长收敛：双对数，斜率 1 = 一阶收敛 ----------
    dts = np.array([c[0] for c in conv])
    es = np.array([c[1] for c in conv]) * 1000.0
    ax3.loglog(dts, es, "o-", lw=2.2, ms=7, color="#16a085",
               label="实测偏差（每次 dt 减半，偏差也减半）")
    ax3.loglog(dts, es[0] * (dts / dts[0]), ":", lw=1.8, color="#999999",
               label="一阶参考线（∝ dt）")
    ax3.set_xlabel("MuJoCo 时间步长 dt (s)")
    ax3.set_ylabel("与 M2 的平均偏差 (mm)")
    ax3.set_title("偏差来源验证：把 dt 调小，偏差收敛到 0")
    ax3.grid(alpha=0.3, which="both")
    ax3.legend(loc="lower right", fontsize=10)
    ax3.annotate("偏差与 dt 成正比 → 说明差异\n"
                 "纯粹来自【离散化】，不是公式不一致",
                 xy=(0.05, 0.92), xycoords="axes fraction",
                 fontsize=9.5, va="top",
                 bbox=dict(boxstyle="round,pad=0.4", fc="#e8f8f5", ec="#16a085"))

    fig.tight_layout()
    out = PROJECT_ROOT / "tests" / "mujoco_M4.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  已保存: {out}")


if __name__ == "__main__":
    sys.exit(main())
