# -*- coding: utf-8 -*-
"""阶段 5 · 单机器人闭环击球 —— 验收自检脚本

一次完整回合：
    对手发球 → 感知 → 估计 → 轨迹预测 → 拦截规划
             → 底盘跑位 → 机械臂举拍 → 命中判定 → 回球

用法：
    python tests/check_single.py
    python tests/check_single.py --plot     # 生成轨迹图
    python tests/check_single.py --view     # 打开窗口看完整过程

验收内容：
    [1] 状态机按 IDLE → TRACK/ALIGN → STRIKE → RECOVER 走完
    [2] 球拍与球的最近距离进入击球窗口（真的打到了）
    [3] 回球速度朝目标区域
    [4] 回球落点接近目标区域
    [5] 全程无 NaN，且感知有丢帧仍能完成
"""

import sys
import time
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
import physics
from agent import SingleBallAgent
from hal import SimBackend


# 对手发球：从右半场打向左机器人（高远球，落在它身前）
SERVE_POS = np.array([-1.5, 0.0, 2.2])
SERVE_VEL = np.array([6.0, 0.0, 3.0])


_results = []


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if detail:
        print(f"         {detail}")
    return ok


def section(title):
    print()
    print("=" * 74)
    print(title)
    print("=" * 74)


# ======================================================================
def run_one_ball(phys, pcfg, prof, arm_cfg, zones, max_time=4.0, view=False):
    """跑一次完整回合，返回全过程记录。"""
    hal = SimBackend(phys, arm_cfg)
    model, data = hal.model, hal.data
    S.reset_scene(model, data, ball_pos=SERVE_POS, ball_vel=SERVE_VEL)

    agent = SingleBallAgent(hal, "left", phys, pcfg, prof, arm_cfg,
                            zones, rng=np.random.default_rng(0))

    viewer = None
    if view:
        from mujoco import viewer as mjviewer      # 用别名，别遮蔽模块名
        viewer = mjviewer.launch_passive(model, data)
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:] = [0.5, 0.0, 1.0]
        viewer.cam.distance = 12.0
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -20.0

    dt = float(model.opt.timestep)
    rec = {"t": [], "state": [], "ball": [], "racket": [], "gap": [],
           "chassis": [], "hit": None}
    hit_info = None
    hit_t = None

    for k in range(int(max_time / dt)):
        t = k * dt
        ball_pos, ball_vel = S.ball_state(data, model)
        ev = agent.step(ball_pos, t)

        if ev.get("hit") and hit_info is None:
            hit_info = ev
            hit_t = t

        # 记录
        rec["t"].append(t)
        rec["state"].append(agent.state)
        rec["ball"].append(ball_pos.copy())
        rec["racket"].append(agent.arm.racket_world.copy())
        rec["gap"].append(float(np.linalg.norm(agent.arm.racket_world - ball_pos)))
        rec["chassis"].append(agent.chassis.position.copy())

        # 施阻力 + 推进（HAL 内部完成球阻力与手臂跟踪）
        hal.step()

        if viewer is not None:
            viewer.sync()

        # 打完且球落地 → 结束（地面接触会把球托在 z = radius，所以用半径判据）
        landed = bool(ball_pos[2] <= phys["radius"] + 2e-3)
        if hit_info is not None and landed and t > hit_t + 0.2:
            break
        # 没打到但球已落地
        if hit_info is None and t > 1.0 and landed:
            break

    for key in ("t", "ball", "racket", "gap", "chassis"):
        rec[key] = np.array(rec[key])
    rec["hit"] = hit_info
    rec["model"] = model
    rec["data"] = data
    rec["agent"] = agent
    if viewer is not None:
        viewer.close()
    return rec


# ======================================================================
def main():
    phys = load_yaml(PROJECT_ROOT / "config" / "physics.yaml")
    pcfg = load_yaml(PROJECT_ROOT / "config" / "perception.yaml")
    prof = load_yaml(PROJECT_ROOT / "config" / "chassis.yaml")["profiles"]["sponge"]
    arm_cfg = load_yaml(PROJECT_ROOT / "config" / "arm.yaml")
    zones = load_yaml(PROJECT_ROOT / "config" / "target_zones.yaml")

    section("阶段 5 · 单机器人闭环击球 · 验收自检")
    print(f"  发球：从 {SERVE_POS.tolist()} 以 {SERVE_VEL.tolist()} m/s 打过来")
    print(f"  感知：{pcfg['fps']} fps，延迟 {pcfg['delay_frames']} 帧，"
          f"检测率 {pcfg['detection_prob']}，噪声 {pcfg['noise_std']} m")
    print(f"  拦截：reach={arm_cfg['link_length']} m，肩高 {C.SHOULDER_HEIGHT:.2f} m")

    t0 = time.perf_counter()
    rec = run_one_ball(phys, pcfg, prof, arm_cfg, zones,
                       view=("--view" in sys.argv))
    calc_time = time.perf_counter() - t0

    states = rec["state"]
    hit = rec["hit"]
    print(f"\n  仿真时长 {rec['t'][-1]:.2f} s（{len(states)} 帧），"
          f"实际计算耗时 {calc_time:.1f} s")

    # ------------------------------------------------------------------
    section("【1】状态机走完整个流程")
    # ------------------------------------------------------------------
    order = ["IDLE", "TRACK", "ALIGN", "STRIKE", "RECOVER"]
    seen = [s for s in order if s in states]
    print("  状态序列（首次出现时刻）：")
    for s in order:
        if s in states:
            i = states.index(s)
            print(f"    {s:<8} @ t = {rec['t'][i]:.3f} s")
        else:
            print(f"    {s:<8} —— 未出现")

    check("经历了 IDLE（待命）", "IDLE" in states)
    check("经历了 TRACK/ALIGN（跑位 + 举拍）",
          ("TRACK" in states) or ("ALIGN" in states))
    check("经历了 STRIKE（等球进入击球窗口）", "STRIKE" in states)
    check("经历了 RECOVER（打完回位）", "RECOVER" in states,
          f"共经历 {len(seen)}/5 个状态")

    # ------------------------------------------------------------------
    section("【2】真的打到了球")
    # ------------------------------------------------------------------
    gap = rec["gap"]
    check("成功判定命中", hit is not None,
          f"命中时刻 t = {hit['t']:.3f} s" if hit else "未命中")

    if hit:
        check(f"击球瞬间球拍与球的距离 < {0.20:.2f} m",
              hit["rack_err"] < 0.20,
              f"球拍-球距离 {hit['rack_err'] * 1000:.1f} mm")
        check("击球点高度合理（不是贴地打的）", hit["hit_pos"][2] > 0.25,
              f"击球点 = {np.round(hit['hit_pos'], 3).tolist()}")
        print(f"       注：肩高只有 {C.SHOULDER_HEIGHT:.2f} m，可达高度带是 "
              f"[{C.SHOULDER_HEIGHT - 0.9:.2f}, {C.SHOULDER_HEIGHT + 0.9:.2f}] m，")
        print(f"           所以羽毛球只能等它降到 0.3~0.4 m 才够得着。"
              f"抬高 SHOULDER_HEIGHT 就能在正常高度击球。")
        print(f"       全程球拍-球最近距离 {gap.min() * 1000:.1f} mm")
    else:
        print(f"       全程球拍-球最近距离 {gap.min() * 1000:.1f} mm")

    # ------------------------------------------------------------------
    section("【3】回球方向与力度")
    # ------------------------------------------------------------------
    if hit:
        vel = hit["vel"]
        tgt = hit["target"]
        hit_pos = hit["hit_pos"]
        # 期望方向：从击球点指向目标区
        want = np.array([tgt[0] - hit_pos[0], tgt[1] - hit_pos[1]])
        want /= np.linalg.norm(want)
        got = vel[:2] / np.linalg.norm(vel[:2])
        ang = np.degrees(np.arccos(np.clip(np.dot(want, got), -1, 1)))

        check("回球水平方向朝着目标区（偏差 < 15°）", ang < 15.0,
              f"与目标方向夹角 {ang:.2f}°；目标区 {hit['zone']}")
        check("回球速度在合理范围（5~20 m/s）",
              5.0 <= hit["speed"] <= 20.0,
              f"初速 {hit['speed']:.1f} m/s，仰角 {hit['elev_deg']:.0f}°，"
              f"v = {np.round(vel, 2).tolist()}")
        check("回球预测落点接近目标区中心（< 1.5 m）",
              hit["plan_err"] < 1.5,
              f"预测落点误差 {hit['plan_err']:.3f} m")
    else:
        for name in ("回球水平方向朝着目标区", "回球速度在合理范围", "回球落点接近目标区"):
            check(name, False, "未命中，无法评估")

    # ------------------------------------------------------------------
    section("【4】数值健康度与感知鲁棒性")
    # ------------------------------------------------------------------
    check("全程无 NaN / Inf",
          bool(np.all(np.isfinite(rec["ball"])))
          and bool(np.all(np.isfinite(rec["racket"]))),
          f"球轨迹 {len(rec['ball'])} 点，球拍轨迹同理")

    if hit:
        ag = rec["agent"]
        total = ag.obs_count + ag.miss_count
        miss_rate = ag.miss_count / max(total, 1)
        check("感知确实有丢帧（不是理想检测）", ag.miss_count > 0,
              f"丢帧 {ag.miss_count}/{total}（{miss_rate:.1%}），"
              f"期望约 {1 - pcfg['detection_prob']:.0%}")

    # ------------------------------------------------------------------
    if "--plot" in sys.argv:
        section("生成闭环过程图")
        make_plot(rec, prof, arm_cfg)

    # ------------------------------------------------------------------
    n_pass = sum(_results)
    n_all = len(_results)
    print()
    print("=" * 74)
    print(f"结果：{n_pass} / {n_all} 项通过")
    print("=" * 74)
    print("阶段 5 单球闭环验收通过 ✅" if n_pass == n_all else "存在未通过项 ❌")
    return 0 if n_pass == n_all else 1


# ======================================================================
def make_plot(rec, prof, arm_cfg):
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
    ball = rec["ball"]
    chassis = rec["chassis"]
    hit = rec["hit"]

    fig = plt.figure(figsize=(10.4, 10.4))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.5, 1.0, 1.0], hspace=0.45)
    ax1, ax2, ax3 = (fig.add_subplot(gs[i]) for i in range(3))

    # ---------- ① 俯视：球轨迹 + 机器人跑位 ----------
    ax1.add_patch(plt.Rectangle((-C.COURT_HALF_X, -C.COURT_HALF_Y),
                                2 * C.COURT_HALF_X, 2 * C.COURT_HALF_Y,
                                fill=False, ec="k", lw=1.2))
    ax1.plot([0, 0], [-C.COURT_HALF_Y, C.COURT_HALF_Y], color="#2980b9", lw=3,
             label="球网")

    if hit:
        i_hit = int(np.argmin(np.abs(t - hit["t"])))
        ax1.plot(ball[:i_hit + 1, 0], ball[:i_hit + 1, 1], "-", lw=2.4,
                 color="#2c3e50", label="来球轨迹")
        ax1.plot(ball[i_hit:, 0], ball[i_hit:, 1], "-", lw=2.4,
                 color="#c0392b", label="回球轨迹")
        ax1.plot(hit["hit_pos"][0], hit["hit_pos"][1], "*", ms=20,
                 color="#f1c40f", markeredgecolor="#7f6000", label="击球点")
        ax1.plot(hit["target"][0], hit["target"][1], "X", ms=13,
                 color="#8e44ad", label=f"目标区中心（{hit['zone']}）")
    else:
        ax1.plot(ball[:, 0], ball[:, 1], "-", lw=2.4, color="#2c3e50",
                 label="来球轨迹")

    ax1.plot(chassis[:, 0], chassis[:, 1], "-", lw=2.0, color="#3498db",
             label="底盘跑位")
    ax1.plot(*C.ROBOT_HOME["left"], "s", ms=9, color="#2c3e50", label="home")

    ax1.set_aspect("equal")
    ax1.set_xlabel("x (m)")
    ax1.set_ylabel("y (m)")
    ax1.set_title("单球闭环：跑位 → 举拍 → 击球 → 回球（俯视）")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8.5)

    # ---------- ② 球拍-球距离 + 状态 ----------
    ax2.plot(t, rec["gap"] * 1000, "-", lw=1.8, color="#8e44ad")
    ax2.axhline(200, color="#c0392b", ls=":", lw=1.4, label="击球窗口 200 mm")
    ax2.set_xlabel("时间 t (s)")
    ax2.set_ylabel("球拍-球距离 (mm)")
    if hit:
        ax2.axvline(hit["t"], color="#f39c12", lw=2, alpha=0.7)
        ax2.annotate(f"命中 @ {hit['t']:.2f}s\n距离 {hit['rack_err'] * 1000:.0f} mm",
                     (hit["t"], 200), textcoords="offset points", xytext=(8, 25),
                     fontsize=9, color="#b9770e")
    ax2.set_title("球拍与球的接近过程（进入窗口即判定命中）")
    ax2.grid(alpha=0.3)
    ax2.legend(loc="upper right", fontsize=9)

    # ---------- ③ 高度 ----------
    ax3.plot(t, ball[:, 2], "-", lw=2.0, color="#2c3e50", label="球高 z")
    ax3.axhline(0, color="k", lw=1.2)
    ax3.set_xlabel("时间 t (s)")
    ax3.set_ylabel("高度 (m)")
    ax3.set_title("球的高度：先飞来、被击打、再飞回去")
    ax3.grid(alpha=0.3)
    ax3.legend(loc="upper right", fontsize=9)

    out = PROJECT_ROOT / "tests" / "single_ball_M5.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  已保存: {out}")


if __name__ == "__main__":
    sys.exit(main())
