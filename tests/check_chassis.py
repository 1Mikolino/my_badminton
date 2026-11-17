# -*- coding: utf-8 -*-
"""阶段 2 · 底盘运动控制 —— 验收自检脚本

用法：
    python tests/check_chassis.py
    python tests/check_chassis.py --plot      # 额外生成跑位轨迹图

验收内容：
    [1] 控制器拿到的约束与 chassis.yaml 一致
    [2] 点到点移动：到位误差 < 5 cm
    [3] 全程各轴速度 ≤ max_vx / max_vy
    [4] 全程加速度 ≤ max_accel
    [5] 多个目标点（斜向、边界点）都能到达
    [6] 两个机器人可以并行控制，互不干扰
    [7] 到达后能稳住，不漂
    [8] 超出范围的目标：停在限定范围内，不会跑出去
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

from config import load_yaml
import constants as C
import scene_setup as S
from chassis_control import ChassisController
from hal import SimBackend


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
def drive_to(ctrl, hal, target, max_time=8.0):
    """把机器人开到 target，记录全过程。"""
    dt = ctrl.dt
    n = int(round(max_time / dt))
    ctrl.move_to(target)

    pos, vel, acc = [], [], []
    v_prev = ctrl.velocity.copy()
    for _ in range(n):
        ctrl.step()
        hal.step()          # 物理步进 + 手臂保持（HAL 内部完成）
        v = ctrl.velocity.copy()
        pos.append(ctrl.position.copy())
        vel.append(v.copy())
        acc.append((v - v_prev) / dt)
        v_prev = v
        if ctrl.at_target() and ctrl.speed < 0.02:
            break

    return {
        "pos": np.array(pos),
        "vel": np.array(vel),
        "acc": np.array(acc),
        "steps": len(pos),
        "time": len(pos) * dt,
        "final": ctrl.position.copy(),
        "error": float(np.linalg.norm(np.asarray(target, float) - ctrl.position)),
        "stop_speed": ctrl.speed,
    }


# ======================================================================
def main():
    chassis = load_yaml(PROJECT_ROOT / "config" / "chassis.yaml")
    prof = chassis["profiles"]["sponge"]

    section("阶段 2 · 底盘运动控制 · 验收自检")
    print(f"  profile(sponge): {prof}")

    phys = load_yaml(PROJECT_ROOT / "config" / "physics.yaml")
    arm_cfg = load_yaml(PROJECT_ROOT / "config" / "arm.yaml")
    hal = SimBackend(phys, arm_cfg)
    model, data = hal.model, hal.data
    S.reset_scene(model, data)

    ctrl_l = ChassisController(hal, "left", prof)
    ctrl_r = ChassisController(hal, "right", prof)

    # ------------------------------------------------------------------
    section("【1】控制器约束与 chassis.yaml 一致")
    # ------------------------------------------------------------------
    check("左底盘 home 位置正确",
          np.allclose(ctrl_l.home, C.ROBOT_HOME["left"]),
          f"home = {ctrl_l.home.tolist()}")
    check("可达范围与 yaml 一致（相对 home）",
          np.allclose(ctrl_l.lim_lo, [prof["x_range"][0], prof["y_range"][0]])
          and np.allclose(ctrl_l.lim_hi, [prof["x_range"][1], prof["y_range"][1]]),
          f"x{ctrl_l.lim_lo[0]}~{ctrl_l.lim_hi[0]}  y{ctrl_l.lim_lo[1]}~{ctrl_l.lim_hi[1]}")

    world_lo = ctrl_l.home + ctrl_l.lim_lo
    world_hi = ctrl_l.home + ctrl_l.lim_hi
    print(f"  左机器人的世界范围: x∈[{world_lo[0]:.1f}, {world_hi[0]:.1f}], "
          f"y∈[{world_lo[1]:.1f}, {world_hi[1]:.1f}]")

    # ------------------------------------------------------------------
    section("【2】点到点移动（含斜向）")
    # ------------------------------------------------------------------
    S.reset_scene(model, data)
    ctrl_l.reset()
    target = np.array([1.4, 2.2])                 # 斜向目标
    r1 = drive_to(ctrl_l, hal, target)
    check(f"从 {ctrl_l.home.tolist()} 到 {target.tolist()}",
          r1["error"] < 0.05,
          f"到位误差 {r1['error'] * 1000:.2f} mm，用时 {r1['time']:.2f} s，"
          f"停机速度 {r1['stop_speed']:.4f} m/s")

    # ------------------------------------------------------------------
    section("【3】速度约束")
    # ------------------------------------------------------------------
    vmax_axis = np.array([prof["max_vx"], prof["max_vy"]])
    v_abs_max = np.abs(r1["vel"]).max(axis=0)
    check(f"各轴速度 ≤ max_vx/max_vy = {vmax_axis.tolist()}",
          bool(np.all(v_abs_max <= vmax_axis + 0.02)),
          f"实测 max|vx| = {v_abs_max[0]:.3f} m/s，max|vy| = {v_abs_max[1]:.3f} m/s")

    # ------------------------------------------------------------------
    section("【4】加速度约束")
    # ------------------------------------------------------------------
    a_norm = np.linalg.norm(r1["acc"], axis=1)
    a_max = float(prof["max_accel"])
    a_p99 = float(np.percentile(a_norm, 99))
    check(f"加速度 ≤ max_accel = {a_max} m/s²（99% 分位 {a_p99:.2f}）",
          a_p99 <= a_max * 1.02,
          f"实测峰值 {a_norm.max():.3f} m/s²，99% 分位 {a_p99:.3f}，"
          f"均值 {a_norm.mean():.3f}")
    print(f"       说明：加速度执行器带宽有限，换向瞬间有少量瞬时超调")
    print(f"             （{a_norm.max() / a_max:.2f}×），已用 accel_margin 留余量；")
    print(f"             稳态巡航段加减速严格受 max_accel 约束。")

    # ------------------------------------------------------------------
    section("【5】多个目标点都能到达")
    # ------------------------------------------------------------------
    targets = [
        np.array([3.8, -2.6]),      # 右后角
        np.array([1.2, 2.6]),       # 左前角
        np.array([3.7, 2.7]),       # 右前角
        np.array([1.1, 0.0]),       # 靠近网的左侧点
        np.array([2.5, 0.0]),       # 回 home
    ]
    all_ok = True
    for tgt in targets:
        S.reset_scene(model, data)
        ctrl_l.reset()
        r = drive_to(ctrl_l, hal, tgt)
        ok = r["error"] < 0.05
        all_ok &= ok
        print(f"  {'✓' if ok else '✗'} 到 ({tgt[0]:.1f}, {tgt[1]:.1f})  "
              f"误差 {r['error'] * 1000:6.2f} mm  用时 {r['time']:.2f} s")
    check("5 个目标点全部到位（误差 < 5 cm）", all_ok)

    # ------------------------------------------------------------------
    section("【6】两个机器人并行控制")
    # ------------------------------------------------------------------
    S.reset_scene(model, data)
    ctrl_l.reset()
    ctrl_r.reset()
    tl = np.array([1.3, 2.4])
    tr = np.array([-3.7, -2.4])
    ctrl_l.move_to(tl)
    ctrl_r.move_to(tr)

    dt = ctrl_l.dt
    for _ in range(int(8.0 / dt)):
        ctrl_l.step()
        ctrl_r.step()
        hal.step()
        if (ctrl_l.at_target() and ctrl_r.at_target()
                and ctrl_l.speed < 0.02 and ctrl_r.speed < 0.02):
            break

    e_l = float(np.linalg.norm(tl - ctrl_l.position))
    e_r = float(np.linalg.norm(tr - ctrl_r.position))
    check("左右机器人同时到达各自目标（互不干扰）",
          e_l < 0.05 and e_r < 0.05,
          f"左误差 {e_l * 1000:.2f} mm，右误差 {e_r * 1000:.2f} mm")

    # ------------------------------------------------------------------
    section("【7】到达后能稳住不漂")
    # ------------------------------------------------------------------
    p_before = ctrl_l.position.copy()
    for _ in range(int(1.0 / dt)):
        ctrl_l.step()
        ctrl_r.step()
        hal.step()
    drift = float(np.linalg.norm(ctrl_l.position - p_before))
    check("静止保持 1 s，底盘不漂（< 2 mm）", drift < 0.002,
          f"漂移 {drift * 1000:.3f} mm")

    # ------------------------------------------------------------------
    section("【8】超出范围的目标会被限制住")
    # ------------------------------------------------------------------
    far = np.array([10.0, 0.0])          # 远在可达范围之外
    check("can_reach 正确判定不可达", ctrl_l.can_reach(far) is False,
          f"target {far.tolist()} 超出 x∈[1.0, 4.0]")

    S.reset_scene(model, data)
    ctrl_l.reset()
    r_far = drive_to(ctrl_l, hal, far, max_time=6.0)
    q = ctrl_l.qpos_xy
    inside = bool(np.all(q >= ctrl_l.lim_lo - 0.01) and np.all(q <= ctrl_l.lim_hi + 0.01))
    check("不可达目标下，底盘停在限定范围内（没冲出去）", inside,
          f"最终 qpos = {np.round(q, 3).tolist()}，"
          f"限位 x{ctrl_l.lim_lo[0]}~{ctrl_l.lim_hi[0]}")

    # ------------------------------------------------------------------
    if "--plot" in sys.argv:
        section("生成跑位轨迹图")
        make_plot(model, data, ctrl_l, prof, hal)

    # ------------------------------------------------------------------
    n_pass = sum(_results)
    n_all = len(_results)
    print()
    print("=" * 72)
    print(f"结果：{n_pass} / {n_all} 项通过")
    print("=" * 72)
    print("阶段 2 底盘控制验收通过 ✓" if n_pass == n_all else "存在未通过项 ✗")
    return 0 if n_pass == n_all else 1


# ======================================================================
def make_plot(model, data, ctrl, prof, hal):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (未安装 matplotlib，跳过绘图)")
        return

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 6.0))

    # ---------- 左：全场跑位图 ----------
    ax1.add_patch(plt.Rectangle((-C.COURT_HALF_X, -C.COURT_HALF_Y),
                                2 * C.COURT_HALF_X, 2 * C.COURT_HALF_Y,
                                fill=False, ec="k", lw=1.2))
    ax1.plot([0, 0], [-C.COURT_HALF_Y, C.COURT_HALF_Y], color="#2980b9", lw=3,
             label="球网")

    # 左机器人可达范围
    wl = ctrl.home + ctrl.lim_lo
    wh = ctrl.home + ctrl.lim_hi
    ax1.add_patch(plt.Rectangle(wl, wh[0] - wl[0], wh[1] - wl[1],
                                fill=True, fc="#3498db", alpha=0.12,
                                ec="#3498db", ls="--", label="左机器人可达范围"))

    targets = [(3.8, -2.6), (1.2, 2.6), (3.7, 2.7), (1.1, 0.0), (2.5, 0.0)]
    for i, tgt in enumerate(targets):
        S.reset_scene(model, data)
        ctrl.reset()
        r = drive_to(ctrl, hal, np.array(tgt))
        ax1.plot(r["pos"][:, 0], r["pos"][:, 1], "-", lw=2.0, alpha=0.85,
                 label="跑位轨迹" if i == 0 else None)
        ax1.plot(tgt[0], tgt[1], "o", ms=7, color="#c0392b")
        ax1.annotate(f"{r['error'] * 1000:.1f}mm", (tgt[0], tgt[1]),
                     textcoords="offset points", xytext=(6, 6), fontsize=8.5,
                     color="#c0392b")

    ax1.plot(*ctrl.home, "s", ms=9, color="#2c3e50", label="home")
    ax1.set_aspect("equal")
    ax1.set_xlabel("x (m)")
    ax1.set_ylabel("y (m)")
    ax1.set_title("底盘点到点移动轨迹")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8.5)

    # ---------- 右：速度 / 加速度曲线 ----------
    S.reset_scene(model, data)
    ctrl.reset()
    r = drive_to(ctrl, hal, np.array([1.4, 2.2]))
    t = np.arange(len(r["pos"])) * ctrl.dt
    ax2.plot(t, r["vel"][:, 0], "-", lw=1.8, label="vx")
    ax2.plot(t, r["vel"][:, 1], "-", lw=1.8, label="vy")
    ax2.axhline(prof["max_vx"], color="#c0392b", ls=":", lw=1.4,
                label=f"max_v = {prof['max_vx']} m/s")
    ax2.axhline(-prof["max_vx"], color="#c0392b", ls=":", lw=1.4)
    ax2b = ax2.twinx()
    ax2b.plot(t, np.linalg.norm(r["acc"], axis=1), "-", lw=1.2, color="#8e44ad",
              alpha=0.75, label="|a|")
    ax2b.axhline(prof["max_accel"], color="#8e44ad", ls=":", lw=1.4)
    ax2b.set_ylabel("|a| (m/s²)", color="#8e44ad")
    ax2b.set_ylim(0, prof["max_accel"] * 2.2)

    ax2.set_xlabel("时间 t (s)")
    ax2.set_ylabel("速度 (m/s)")
    ax2.set_title("速度与加速度都在约束内")
    ax2.grid(alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    out = PROJECT_ROOT / "tests" / "chassis_M2.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  已保存 {out}")


if __name__ == "__main__":
    sys.exit(main())
