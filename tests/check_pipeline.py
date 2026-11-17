# -*- coding: utf-8 -*-
"""
端到端管线验证：MuJoCo 真实世界 → 感知 → 估计 → 预测 → 对比

数据流：
    MuJoCo 球的真实状态
        → PerceptionPipeline   采样 / 噪声 / 2 帧延迟 / 漏检
        → KalmanBallEstimator  估计位置与速度
        → physics.rollout      预测后续轨迹与落点
        → 与 MuJoCo 实际轨迹、实际落点对比

这一步的意义：
    在前面的里程碑里，M3 用的是 physics.step 造出来的"假真值"。
    现在真值来自 MuJoCo —— 感知、估计、预测三层第一次跑在真正的物理引擎上。
    而且不需要机器人会挥拍，就能回答"我预测的落点对不对"。

用法：
    python tests/check_pipeline.py
    python tests/check_pipeline.py --plot      # 额外生成 tests/pipeline_M3.png

退出码：全部通过 = 0，有失败 = 1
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
import physics
from perception import PerceptionPipeline
from estimator import KalmanBallEstimator

XML_PATH = PROJECT_ROOT / "models" / "minimal_scene.xml"
BALL_BODY = "shuttlecock"
BALL_GEOM = "ball"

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
    print("=" * 72)
    print(title)
    print("=" * 72)


# ============================ MuJoCo 侧 ============================
def build_model(param):
    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    model.opt.gravity[:] = [0.0, 0.0, -param["gravity"]]
    model.opt.timestep = param["sim_dt"]
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, BALL_BODY)
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, BALL_GEOM)
    return model, bid, gid


def reset_ball(model, data):
    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    data.qpos[0:3] = POS0
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[0:3] = VEL0
    data.xfrc_applied[:] = 0.0
    mujoco.mj_forward(model, data)


def apply_drag(data, bid, param):
    """空气阻力，Cd 复用 M2 的 physics.drag_coefficient()。"""
    v = np.asarray(data.qvel[0:3], dtype=float)
    speed = float(np.linalg.norm(v))
    if speed < 1e-9:
        data.xfrc_applied[bid, :] = 0.0
        return
    area = np.pi * param["radius"] ** 2
    cd = float(physics.drag_coefficient(speed, param))
    data.xfrc_applied[bid, 0:3] = -0.5 * param["air_density"] * cd * area * speed * v
    data.xfrc_applied[bid, 3:6] = 0.0


# ============================ M2 侧：从某个状态预测落点 ============================
def predict_landing(pos, vel, param):
    """用 M2 的 rollout 从给定状态外推，返回 (落点, 整条预测轨迹) 或 (None, traj)。

    如果 horizon 内没落地，落点返回 None。
    """
    traj = physics.rollout(pos, vel, param)
    if traj[-1, 2] <= param["ground_z"] + 1e-9:
        return traj[-1].copy(), traj
    return None, traj


# ============================ 主流程 ============================
def run_pipeline(param, cfg, horizon=2.0):
    """跑一整条端到端管线，返回每个感知帧的记录。"""
    model, bid, gid = build_model(param)
    data = mujoco.MjData(model)
    reset_ball(model, data)

    sim_dt = model.opt.timestep                 # 0.008
    frame_dt = 1.0 / cfg["fps"]                 # 0.008333

    pipe = PerceptionPipeline(cfg)
    est = KalmanBallEstimator(cfg, param)

    rec = {k: [] for k in ("t", "true_pos", "true_vel", "obs",
                           "est_pos", "est_vel",
                           "land_est", "land_oracle")}
    pred_trajs = []

    t_sim = 0.0
    next_frame_t = 0.0
    sim_traj = [data.qpos[0:3].copy()]

    while t_sim < horizon:
        # ---------- 到点就采一帧，跑感知 + 估计 + 预测 ----------
        if t_sim + 1e-12 >= next_frame_t:
            true_pos = data.qpos[0:3].copy()
            true_vel = data.qvel[0:3].copy()

            z = pipe.step(true_pos)              # ① 感知：噪声 + 延迟 + 漏检
            est.step(z, frame_dt)                # ② 估计：Kalman（含延迟补偿）

            rec["t"].append(t_sim)
            rec["true_pos"].append(true_pos)
            rec["true_vel"].append(true_vel)
            rec["obs"].append(np.full(3, np.nan) if z is None else z)

            if est.initialized:
                ep, ev = est.position, est.velocity
                rec["est_pos"].append(ep)
                rec["est_vel"].append(ev)
                # ③ 预测：用估计状态外推落点
                l_est, traj_e = predict_landing(ep, ev, param)
                pred_trajs.append(traj_e)
            else:
                rec["est_pos"].append(np.full(3, np.nan))
                rec["est_vel"].append(np.full(3, np.nan))
                l_est = None

            # 参照组：用 MuJoCo 真值状态预测（完美感知的"上界"）
            l_oracle, _ = predict_landing(true_pos, true_vel, param)

            rec["land_est"].append(np.full(3, np.nan) if l_est is None else l_est)
            rec["land_oracle"].append(np.full(3, np.nan) if l_oracle is None else l_oracle)

            next_frame_t += frame_dt

        # ---------- MuJoCo 推进一步 ----------
        apply_drag(data, bid, param)
        mujoco.mj_step(model, data)
        t_sim += sim_dt
        sim_traj.append(data.qpos[0:3].copy())
        if data.qpos[2] < 0.0:
            break

    # ---------- 实际的精确落点（末两点线性插值到 z=0） ----------
    sim_traj = np.array(sim_traj)
    p_prev, p_cur = sim_traj[-2], sim_traj[-1]
    alpha = p_prev[2] / (p_prev[2] - p_cur[2])
    actual_land = p_prev + alpha * (p_cur - p_prev)

    for k in ("t", "true_pos", "true_vel", "obs", "est_pos", "est_vel",
              "land_est", "land_oracle"):
        rec[k] = np.array(rec[k])
    rec["sim_traj"] = sim_traj
    rec["actual_land"] = actual_land
    rec["pred_trajs"] = pred_trajs
    return rec


def main():
    param = load_yaml(PROJECT_ROOT / "config" / "physics.yaml")
    cfg = load_yaml(PROJECT_ROOT / "config" / "perception.yaml")

    section("端到端管线验证 · MuJoCo → 感知 → 估计 → 预测")
    print(f"  真值来源 : MuJoCo（dt={param['sim_dt']}s，阻力复用 physics.drag_coefficient）")
    print(f"  感知     : {cfg['fps']} fps，延迟 {cfg['delay_frames']} 帧，"
          f"检测率 {cfg['detection_prob']}，噪声 σ={cfg['noise_std']} m")
    print(f"  估计     : KalmanBallEstimator（预测走 M2 的 RK4，含延迟补偿）")
    print(f"  预测     : physics.rollout，horizon={param['rollout_horizon']}s")

    rec = run_pipeline(param, cfg)
    actual = rec["actual_land"]
    true_pos = rec["true_pos"]
    t = rec["t"]

    print(f"\n  MuJoCo 实际落点 = ({actual[0]:.4f}, {actual[1]:.4f}, {actual[2]:.4f}) m")
    print(f"  实际飞行时间 ≈ {t[-1]:.3f} s，感知帧数 = {len(t)}")

    # ==================================================================
    section("【1】感知管线跑在 MuJoCo 真值上")
    # ==================================================================
    miss = int(np.sum(~np.isfinite(rec["obs"]).all(axis=1)))
    ratio = miss / len(t)
    expected = 1.0 - cfg["detection_prob"]
    check("产生了观测，也有 None（漏检）", 0 < miss < len(t),
          f"漏检 {miss} / {len(t)} 帧")
    check(f"漏检比例 ≈ 1 - detection_prob = {expected:.2f}",
          abs(ratio - expected) < 0.05,
          f"实测 {ratio:.3f}（含前 {cfg['delay_frames']} 帧延迟未满）")

    # ⚠️ 观测是【延迟 delay_frames 帧】的。直接拿它和"当前真值"比，
    #    会把「延迟造成的位移偏差」算进「噪声」里——必须与它真正对应的那一帧对齐再比。
    dly = cfg["delay_frames"]
    obs_a = rec["obs"][dly:]
    true_a = true_pos[:len(t) - dly]
    ok_a = np.isfinite(obs_a).all(axis=1)
    sigma_meas = float((obs_a[ok_a] - true_a[ok_a]).std())

    ok_raw = np.isfinite(rec["obs"]).all(axis=1)
    sigma_raw = float((rec["obs"][ok_raw] - true_pos[ok_raw]).std())

    check("观测噪声量级与 noise_std 相符（按延迟对齐后比较）",
          abs(sigma_meas - cfg["noise_std"]) < 0.004,
          f"对齐后 σ = {sigma_meas:.4f} m（期望 {cfg['noise_std']}）；"
          f"不对齐时 σ = {sigma_raw:.4f} m，差额来自 {dly} 帧延迟而非噪声")

    # ==================================================================
    section("【2】Kalman 估计 vs 原始观测（真值是 MuJoCo）")
    # ==================================================================
    valid = np.isfinite(rec["est_pos"]).all(axis=1) & np.isfinite(rec["obs"]).all(axis=1)
    e_obs = np.linalg.norm(rec["obs"][valid] - true_pos[valid], axis=1)
    e_est = np.linalg.norm(rec["est_pos"][valid] - true_pos[valid], axis=1)
    gain = 100 * (1 - e_est.mean() / e_obs.mean())

    check("Kalman 估计比原始观测更准",
          e_est.mean() < e_obs.mean(),
          f"观测 {e_obs.mean() * 1000:.2f} mm → 估计 {e_est.mean() * 1000:.2f} mm"
          f"（降低 {gain:.1f}%）")
    check("改善幅度 ≥ 50%", gain >= 50.0, f"降低 {gain:.1f}%")

    # ==================================================================
    section("【3】落点预测误差（核心指标）")
    # ==================================================================
    land_est = rec["land_est"]
    land_oracle = rec["land_oracle"]

    def land_err(arr):
        d = np.linalg.norm(arr - actual, axis=1)
        d[np.isnan(d)] = np.nan
        return d

    de = land_err(land_est)
    do = land_err(land_oracle)

    n_est = int(np.sum(np.isfinite(de)))
    n_oracle = int(np.sum(np.isfinite(do)))
    print(f"  能给出有效落点预测的帧数：估计 {n_est} / {len(t)}，"
          f"真值 {n_oracle} / {len(t)}")
    print()

    # 收敛性：后半段（球飞了一半之后）预测应该明显更准
    half = len(t) // 2
    early = np.nanmean(de[:half])
    late = np.nanmean(de[half:])
    print(f"  落点预测误差（估计状态）：")
    print(f"    前半段（t<{t[half]:.2f}s）平均 {early * 100:.2f} cm")
    print(f"    后半段（t>{t[half]:.2f}s）平均 {late * 100:.2f} cm")
    print(f"    最后一帧            {de[np.isfinite(de)][-1] * 100:.2f} cm")
    print()
    print(f"  落点预测误差（MuJoCo 真值状态，完美感知的上界）：")
    print(f"    平均 {np.nanmean(do) * 100:.2f} cm，"
          f"最后一帧 {do[np.isfinite(do)][-1] * 100:.2f} cm")

    check("落点预测随时间收敛（后半段明显优于前半段）",
          late < early * 0.6,
          f"前半段 {early * 100:.2f} cm → 后半段 {late * 100:.2f} cm")

    final_est = de[np.isfinite(de)][-1]
    check("落地前最后一帧的落点预测误差 < 15 cm",
          final_est < 0.15,
          f"{final_est * 100:.2f} cm")

    # ==================================================================
    section("【4】感知/估计这一层让落点预测差了多少")
    # ==================================================================
    avg_est = np.nanmean(de)
    avg_oracle = np.nanmean(do)
    print(f"  用 MuJoCo 真值状态预测（上界）  : 平均 {avg_oracle * 100:6.2f} cm")
    print(f"  用 Kalman 估计状态预测（实际）  : 平均 {avg_est * 100:6.2f} cm")
    print(f"  → 感知 + 估计的代价             : 多出 {(avg_est - avg_oracle) * 100:6.2f} cm")
    print()
    print("  这正是 M0 思考题 1 说的：'用真值跑出来的成绩是理想上限，")
    print("  接入真实感知后掉多少，就是感知这一层要优化的目标。'")

    check("即使叠加了噪声/延迟/漏检，落点预测依然可用（平均 < 30 cm）",
          avg_est < 0.30,
          f"平均 {avg_est * 100:.2f} cm，上界 {avg_oracle * 100:.2f} cm")

    # ==================================================================
    if "--plot" in sys.argv:
        section("生成管线图")
        make_plot(rec, param, cfg, de, do)

    # ==================================================================
    n_pass = sum(_results)
    n_all = len(_results)
    print()
    print("=" * 72)
    print(f"结果：{n_pass} / {n_all} 项通过")
    print("=" * 72)
    print("端到端管线验证通过 ✅" if n_pass == n_all else "存在未通过项 ❌")
    return 0 if n_pass == n_all else 1


# ============================ 绘图 ============================
def make_plot(rec, param, cfg, de, do):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (未安装 matplotlib，跳过绘图)")
        return

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    t = rec["t"]
    true_pos = rec["true_pos"]
    est_pos = rec["est_pos"]
    obs = rec["obs"]
    actual = rec["actual_land"]
    sxy = rec["sim_traj"]

    fig = plt.figure(figsize=(10.2, 11.0))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.5, 1.0, 1.0], hspace=0.38)
    ax1, ax2, ax3 = (fig.add_subplot(gs[i]) for i in range(3))

    # ---------- ① 真实轨迹 + 观测 + 估计 + 若干预测 ----------
    ax1.plot(sxy[:, 0], sxy[:, 2], "-", lw=3.0, color="#2c3e50",
             label="MuJoCo 真实轨迹", zorder=3)
    ax1.plot(obs[:, 0], obs[:, 2], "o", ms=3.0, color="#95a5a6", alpha=0.6,
             label="带噪声观测（含漏检）", zorder=2)
    ax1.plot(est_pos[:, 0], est_pos[:, 2], "-", lw=1.8, color="#c0392b",
             label="Kalman 估计", zorder=4)

    # 每隔一段取一帧，画出当时的【落点预测轨迹】，看它一步步贴近真实弧线。
    # 只从飞行 1/4 处开始画：更早的预测还没收敛，会把坐标轴撑爆；
    # 那段"早期预测很差"的故事交给第 3 张图去讲。
    finite = np.isfinite(est_pos).all(axis=1)
    start = max(5, len(t) // 4)
    step = max(1, (len(t) - 1 - start) // 5)
    idxs = [i for i in range(start, len(t) - 1, step) if finite[i]]
    for j, i in enumerate(idxs):
        ep, ev = est_pos[i], rec["est_vel"][i]
        _, tr = predict_landing(ep, ev, param)
        ax1.plot(tr[:, 0], tr[:, 2], "--", lw=1.2, color="#e67e22",
                 alpha=0.30 + 0.60 * j / max(1, len(idxs) - 1),
                 label="各时刻的落点预测（越晚越清晰）" if j == 0 else None,
                 zorder=1)

    ax1.plot([actual[0]], [0], "*", ms=18, color="#f1c40f",
             markeredgecolor="#7f6000", label=f"实际落点 x={actual[0]:.3f} m", zorder=5)
    ax1.axhline(0, color="black", lw=1.2)
    ax1.set_xlabel("水平位移 x (m)")
    ax1.set_ylabel("高度 z (m)")
    ax1.set_title("端到端管线：MuJoCo 真值 → 感知 → 估计 → 预测")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper right", fontsize=9)

    # ---------- ② 位置误差 ----------
    valid = np.isfinite(obs).all(axis=1) & np.isfinite(est_pos).all(axis=1)
    ax2.plot(t[valid], np.linalg.norm(obs[valid] - true_pos[valid], axis=1) * 1000,
             "-", lw=1.2, color="#95a5a6", label="观测误差")
    ax2.plot(t[valid], np.linalg.norm(est_pos[valid] - true_pos[valid], axis=1) * 1000,
             "-", lw=1.8, color="#c0392b", label="Kalman 估计误差")
    ax2.set_xlabel("时间 t (s)")
    ax2.set_ylabel("位置误差 (mm)")
    ax2.set_title(f"【第 2 层】估计误差："
                  f"{np.nanmean(np.linalg.norm(est_pos[valid] - true_pos[valid], axis=1)) * 1000:.2f} mm "
                  f"（观测 {np.nanmean(np.linalg.norm(obs[valid] - true_pos[valid], axis=1)) * 1000:.2f} mm）")
    ax2.grid(alpha=0.3)
    ax2.set_ylim(bottom=0)
    ax2.legend(loc="upper right", fontsize=9)

    # ---------- ③ 落点预测误差收敛 ----------
    ax3.plot(t, do * 100, "-", lw=1.6, color="#2c3e50",
             label=f"用 MuJoCo 真值状态预测（上界，平均 {np.nanmean(do) * 100:.2f} cm）")
    ax3.plot(t, de * 100, "-", lw=2.0, color="#c0392b",
             label=f"用 Kalman 估计状态预测（平均 {np.nanmean(de) * 100:.2f} cm）")
    ax3.set_xlabel("时间 t (s)")
    ax3.set_ylabel("落点预测误差 (cm)")
    ax3.set_title("【第 3 层】落点预测误差：随时间收敛到 0")
    ax3.grid(alpha=0.3)
    ax3.set_ylim(bottom=0)
    ax3.legend(loc="upper right", fontsize=9)
    ax3.annotate("越接近落地，预测越准——\n这就是「来球可预测性」随时间的提升",
                 xy=(0.55, 0.55), xycoords="axes fraction",
                 fontsize=9.5, va="top",
                 bbox=dict(boxstyle="round,pad=0.4", fc="#fdf6e3", ec="#d9b96a"))

    out = PROJECT_ROOT / "tests" / "pipeline_M3.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  已保存: {out}")


if __name__ == "__main__":
    sys.exit(main())
