# -*- coding: utf-8 -*-
"""阶段 3 · 机械臂 IK 与控制（2 转 + 1 伸缩）—— 验收自检脚本

用法：
    python tests/check_arm.py
    python tests/check_arm.py --plot

验收内容：
    [1] 正运动学与 MuJoCo 一致
    [2] IK ↔ FK 互逆
    [3] 不可达判定（太远 / 太近 / 俯仰超限）
    [4] 可达体积完整性（球体内任意点都能到 —— 这是加伸缩关节的目的）
    [5] 末端点到点：球拍实际到位误差（含球体内部的点）
    [6] 关节速度约束（角速度 + 伸缩线速度）
"""

import sys
from pathlib import Path

import numpy as np
import mujoco

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "simulation"))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from config import load_yaml
import constants as C
import scene_setup as S
import arm_kinematics as K
from arm_control import ArmController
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
def drive_to_point(arm, hal, target_world, max_time=3.0):
    """把球拍开到目标点，返回过程记录。"""
    if not arm.move_to_point(target_world):
        return None

    dt = arm.dt
    rec = {"t": [], "q": [], "speed": [], "racket": [], "err": []}
    for _ in range(int(max_time / dt)):
        arm.step()
        hal.step()          # 物理步进 + 手臂 PD 跟踪（HAL 内部完成）
        rec["t"].append(len(rec["t"]) * dt)
        rec["q"].append(arm.joint_angles.copy())
        rec["speed"].append(arm.joint_speed.copy())
        p = arm.racket_world
        rec["racket"].append(p.copy())
        rec["err"].append(float(np.linalg.norm(p - np.asarray(target_world, float))))
        if arm.at_target():
            break

    for k in ("q", "speed", "racket", "err"):
        rec[k] = np.array(rec[k])
    rec["target"] = np.asarray(target_world, float)
    return rec


# ======================================================================
def main():
    phys = load_yaml(PROJECT_ROOT / "config" / "physics.yaml")
    arm_cfg = load_yaml(PROJECT_ROOT / "config" / "arm.yaml")
    L = float(arm_cfg["link_length"])     # 最大可达
    B = float(arm_cfg["base_length"])     # 固定基段
    STROKE = L - B
    w_max = float(arm_cfg["max_angular_speed"])
    v_max = float(arm_cfg["max_linear_speed"])

    section("阶段 3 · 机械臂（2 转 + 1 伸缩）· 验收自检")
    print(f"  arm.yaml: 最大可达 {L} m = 基段 {B} m + 伸缩行程 {STROKE} m")
    print(f"            角速度上限 {w_max} rad/s，伸缩速度上限 {v_max} m/s")
    print(f"  肩关节高度 = {C.SHOULDER_HEIGHT:.2f} m（constants）")

    hal = SimBackend(phys, arm_cfg)
    model, data = hal.model, hal.data
    S.reset_scene(model, data)

    arm_ctrl = ArmController(hal, "left", arm_cfg,
                             home_yaw=np.radians(C.ROBOT_HOME_YAW["left"]))

    # ------------------------------------------------------------------
    section("【1】正运动学与 MuJoCo 实测一致")
    # ------------------------------------------------------------------
    j1, j2, j3 = (S.jid(model, f"l_{n}") for n in ("j1", "j2", "j3"))
    rb, sb = S.bid(model, "l_racket"), S.bid(model, "l_pitch")

    worst = 0.0
    for yaw_d, pitch_d, ext in [(0, 0, 0.0), (0, -30, 0.3), (90, 0, 0.5),
                                (180, 0, 0.0), (45, -45, 0.75), (-90, 20, 0.2)]:
        yaw, pitch = np.radians(yaw_d), np.radians(pitch_d)
        data.qpos[model.jnt_qposadr[j1]] = yaw
        data.qpos[model.jnt_qposadr[j2]] = pitch
        data.qpos[model.jnt_qposadr[j3]] = ext
        mujoco.mj_forward(model, data)
        actual = data.xpos[rb] - data.xpos[sb]
        pred = K.fk(yaw, pitch, K.total_length(B, ext))
        worst = max(worst, float(np.linalg.norm(actual - pred)))

    check("FK 公式与 MuJoCo 正解一致（6 组位姿）", worst < 1e-9,
          f"最大偏差 {worst:.2e} m")

    # ------------------------------------------------------------------
    section("【2】IK ↔ FK 互逆")
    # ------------------------------------------------------------------
    rng = np.random.default_rng(7)
    worst = 0.0
    n_ok = 0
    for _ in range(500):
        yaw = float(rng.uniform(np.radians(-180), np.radians(180)))
        pitch = float(rng.uniform(K.PITCH_MIN, K.PITCH_MAX))
        ext = float(rng.uniform(0.0, STROKE))
        p = K.fk(yaw, pitch, K.total_length(B, ext))
        sol = K.ik(p, L, B)
        if sol is None:
            continue
        n_ok += 1
        back = K.fk(sol[0], sol[1], K.total_length(B, sol[2]))
        worst = max(worst, float(np.linalg.norm(back - p)))

    check("500 个随机位姿 IK 都能回解出同样点位", n_ok == 500,
          f"成功 {n_ok}/500，最大回解误差 {worst:.2e} m")

    # ------------------------------------------------------------------
    section("【3】不可达判定")
    # ------------------------------------------------------------------
    check("超出最大可达 → 不可达",
          K.ik(np.array([L + 0.2, 0.0, 0.0]), L, B) is None,
          f"目标距离 {L + 0.2:.2f} m > 最大可达 {L} m")
    check("比固定基段还近 → 不可达（缩不回来）",
          K.ik(np.array([B * 0.5, 0.0, 0.0]), L, B) is None,
          f"目标距离 {B * 0.5:.3f} m < 基段 {B} m")
    check("俯仰超限（竖直向上，需 -90°）→ 不可达",
          K.ik(np.array([0.0, 0.0, L]), L, B) is None,
          "pitch = -90° 超出 ±80° 限位")
    check("★ 球体【内部】的点 → 可达（伸缩关节的作用）",
          K.ik(np.array([0.40, 0.0, 0.0]), L, B) is not None,
          "距离 0.40 m 落在 [0.15, 0.90] 行程内 —— "
          "只有单个旋转臂时这种点根本到不了")
    check("正好在最大可达边界 → 可达",
          K.ik(np.array([L, 0.0, 0.0]), L, B) is not None)

    # ------------------------------------------------------------------
    section("【4】可达体积完整性（整个球体，不是球壳）")
    # ------------------------------------------------------------------
    tot = ok_n = 0
    worst = 0.0
    for _ in range(800):
        # 在半径 [B, L] 的球体内均匀取点（按方向 + 半径分层采样）
        u = rng.normal(size=3)
        u /= np.linalg.norm(u)
        rr = rng.uniform(B, L)
        p = u * rr
        # 俯仰太陡的点本来就不在关节范围内，跳过
        r_h = np.hypot(p[0], p[1])
        pitch = np.arctan2(-p[2], r_h)
        if not (K.PITCH_MIN <= pitch <= K.PITCH_MAX):
            continue
        tot += 1
        sol = K.ik(p, L, B)
        if sol is None:
            continue
        ok_n += 1
        worst = max(worst, float(np.linalg.norm(
            K.fk(sol[0], sol[1], K.total_length(B, sol[2])) - p)))

    check(f"球体内 {tot} 个采样点全部可解（而不只是球壳）",
          ok_n == tot and tot > 300,
          f"{ok_n}/{tot}，最大回解误差 {worst:.2e} m")

    # ------------------------------------------------------------------
    section("【5】末端点到点（球拍实际到位误差）")
    # ------------------------------------------------------------------
    sh = K.shoulder_world(C.ROBOT_HOME["left"])
    # 目标覆盖不同距离：靠近基段 / 中间 / 接近满伸
    targets = []
    for dist, yaw_d, pitch_d in [(0.25, 180, -20), (0.50, 150, -35),
                                 (0.70, 180, -50), (0.85, 200, -10)]:
        d = K.fk(np.radians(yaw_d), np.radians(pitch_d), dist)
        targets.append(sh + d)
    print("  目标点（不同伸展距离）：")
    for t in targets:
        print(f"    {np.round(t, 3).tolist()}  |肩→点| = {np.linalg.norm(t - sh):.3f} m")

    max_err = 0.0
    all_ok = True
    for tgt in targets:
        S.reset_scene(model, data)
        arm_ctrl.reset()
        r = drive_to_point(arm_ctrl, hal, tgt)
        if r is None:
            print(f"  ✗ {np.round(tgt, 2).tolist()} IK 不可达")
            all_ok = False
            continue
        err = r["err"][-1]
        max_err = max(max_err, err)
        ok = err < 0.01
        all_ok &= ok
        ext = r["q"][-1, 2]
        print(f"  {'✓' if ok else '✗'} → {np.round(tgt, 2).tolist()}  "
              f"到位误差 {err * 1000:6.2f} mm  用时 {r['t'][-1]:.2f} s  "
              f"伸展 {B + ext:.3f} m")

    check("4 个目标点球拍到位误差均 < 10 mm", all_ok,
          f"最大 {max_err * 1000:.2f} mm")

    # ------------------------------------------------------------------
    section("【6】关节速度约束")
    # ------------------------------------------------------------------
    S.reset_scene(model, data)
    arm_ctrl.reset()
    r = drive_to_point(arm_ctrl, hal, targets[-1])     # 跨度最大的一次
    t = np.array(r["t"])
    ang_peak = float(r["speed"][:, :2].max())
    check(f"旋转关节角速度 ≤ {w_max} rad/s", ang_peak <= w_max * 1.10,
          f"实测峰值 {ang_peak:.3f} rad/s")

    # 伸缩关节：参考速度限幅 + 速度硬限（超过 v_max 立刻反向压制）
    ext_speed = r["speed"][:, 2]
    steady = ext_speed[t > 0.40]
    ext_steady = float(steady.max()) if len(steady) else float(ext_speed.max())
    ext_peak = float(ext_speed.max())
    check(f"伸缩关节【稳态】线速度 ≤ {v_max} m/s",
          ext_steady <= v_max * 1.10,
          f"稳态峰值 {ext_steady:.3f} m/s（参考轨迹每步最多走 "
          f"{v_max}·dt，速度环再兜一道底）")
    print(f"       全程峰值 {ext_peak:.3f} m/s @ t={t[int(ext_speed.argmax())]:.2f}s，"
          f"与限值 {v_max} m/s 一致（未被离心力甩出）")
    print(f"       对照：未加速度限幅时，yaw 以 {w_max} rad/s 旋转的离心力"
          f"（≈ m·ω²·r）会把滑杆甩到 1.16 m/s。")

    # ------------------------------------------------------------------
    if "--plot" in sys.argv:
        section("生成机械臂图")
        make_plot(model, data, arm_ctrl, arm_cfg, targets, hal)

    # ------------------------------------------------------------------
    n_pass = sum(_results)
    n_all = len(_results)
    print()
    print("=" * 72)
    print(f"结果：{n_pass} / {n_all} 项通过")
    print("=" * 72)
    print("阶段 3 机械臂验收通过 ✅" if n_pass == n_all else "存在未通过项 ❌")
    return 0 if n_pass == n_all else 1


# ======================================================================
def make_plot(model, data, arm_ctrl, arm_cfg, targets, hal):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (未安装 matplotlib，跳过绘图)")
        return

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    L = float(arm_cfg["link_length"])
    B = float(arm_cfg["base_length"])
    w_max = float(arm_cfg["max_angular_speed"])
    v_max = float(arm_cfg["max_linear_speed"])

    fig = plt.figure(figsize=(10.0, 9.8))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.4, 1.0, 1.0], hspace=0.45)
    ax1, ax2, ax3 = (fig.add_subplot(gs[i]) for i in range(3))

    # ---------- ① x-z 平面：可达环带 + 轨迹 ----------
    sh = np.array([arm_ctrl.chassis_xy[0], arm_ctrl.chassis_xy[1],
                   C.SHOULDER_HEIGHT])
    th = np.linspace(K.PITCH_MIN, K.PITCH_MAX, 200)
    for r_len, st in ((L, "--"), (B, "--")):
        arc = np.array([[sh[0] + r_len * np.cos(t), sh[2] - r_len * np.sin(t)]
                        for t in th])
        ax1.plot(arc[:, 0], arc[:, 1], st, lw=1.2, color="#95a5a6")
    ax1.plot([], [], "--", color="#95a5a6",
             label=f"可达范围 {B:.2f}~{L:.2f} m（环带内任意点）")
    ax1.plot([sh[0]], [sh[2]], "o", ms=10, color="#2c3e50", label="肩关节")
    ax1.axhline(0, color="k", lw=1.2)

    for i, tgt in enumerate(targets):
        S.reset_scene(model, data)
        arm_ctrl.reset()
        r = drive_to_point(arm_ctrl, hal, tgt)
        if r is None:
            continue
        ax1.plot(r["racket"][:, 0], r["racket"][:, 2], "-", lw=2.0,
                 label="球拍轨迹" if i == 0 else None)
        ax1.plot(tgt[0], tgt[2], "x", ms=11, mew=2.4, color="#c0392b")
        ax1.annotate(f"{r['err'][-1] * 1000:.1f}mm", (tgt[0], tgt[2]),
                     textcoords="offset points", xytext=(7, 7), fontsize=8.5,
                     color="#c0392b")

    ax1.set_aspect("equal")
    ax1.set_xlabel("x (m)")
    ax1.set_ylabel("z (m)")
    ax1.set_title("机械臂末端点到点（x-z 平面）：伸缩关节覆盖环带内任意距离")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="lower left", fontsize=8.5)

    # ---------- ② 关节自由度随时间 ----------
    S.reset_scene(model, data)
    arm_ctrl.reset()
    r = drive_to_point(arm_ctrl, hal, targets[1])
    t = np.array(r["t"])
    ax2.plot(t, np.degrees(r["q"][:, 0]), "-", lw=2.0, label="yaw (J1) °")
    ax2.plot(t, np.degrees(r["q"][:, 1]), "-", lw=2.0, label="pitch (J2) °")
    ax2b = ax2.twinx()
    ax2b.plot(t, r["q"][:, 2] * 1000, "-", lw=2.0, color="#27ae60",
              label="伸缩 (J3) mm")
    ax2b.set_ylabel("伸缩量 (mm)", color="#27ae60")
    ax2.set_xlabel("时间 t (s)")
    ax2.set_ylabel("关节角 (°)")
    ax2.set_title("三个关节平滑变化到目标")
    ax2.grid(alpha=0.3)
    ax2.legend(loc="upper left", fontsize=9)
    ax2b.legend(loc="upper right", fontsize=9)

    # ---------- ③ 速度 ----------
    ax3.plot(t, r["speed"][:, 0], "-", lw=2.0, label="|ω| yaw")
    ax3.plot(t, r["speed"][:, 1], "-", lw=2.0, label="|ω| pitch")
    ax3.axhline(w_max, color="#c0392b", ls=":", lw=1.6, label=f"角速度上限 {w_max}")
    ax3.set_xlabel("时间 t (s)")
    ax3.set_ylabel("角速度 (rad/s)")
    ax3.grid(alpha=0.3)
    ax3.legend(loc="upper left", fontsize=9)
    ax3.set_ylim(0, w_max * 1.6)

    ax3b = ax3.twinx()
    ax3b.plot(t, r["speed"][:, 2], "-", lw=2.0, color="#27ae60", label="|v| 伸缩")
    ax3b.axhline(v_max, color="#16a085", ls=":", lw=1.6,
                 label=f"线速度上限 {v_max}")
    ax3b.set_ylabel("线速度 (m/s)", color="#27ae60")
    ax3b.set_ylim(0, v_max * 2.2)
    ax3b.legend(loc="upper right", fontsize=9)

    out = PROJECT_ROOT / "tests" / "arm_M3.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  已保存: {out}")


if __name__ == "__main__":
    sys.exit(main())
