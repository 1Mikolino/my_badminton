# -*- coding: utf-8 -*-
"""阶段 4 · 拦截落点规划 —— 验收自检脚本

用法：
    python tests/check_hit_plan.py
    python tests/check_hit_plan.py --plot

验收内容：
    [1] 对真实来球轨迹能给出合理的拦截点
    [2] 三个约束（竖直可达 / 水平可达 / 来得及）都真的生效
    [3] 完全够不到的球 → 返回 None（放球）
    [4] 评分会优先选"高度合适、提前量充足、底盘少跑"的点
    [5] 底盘赶路时间估算正确

附加（回答"真实机器人参数有没有影响"）：
    [A] 臂长 reach 对竖直可达范围的影响
    [B] 臂长 reach 对场地覆盖率的影响
    [C] 肩高 shoulder_z 对覆盖能力的影响  ← 这一项最容易被忽略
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
import physics
from hit_plan import InterceptPlanner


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
# 覆盖能力分析
# ======================================================================
def coverage_fraction(profile, home, reach, shoulder_z, z, nx=60, ny=30):
    """左半场在高度 z 上，有多少比例的位置是"底盘动一下、臂就够得到"的。

    判据：球到【底盘可达矩形】的最近水平距离 ≤ √(reach² − dz²)
    """
    dz = z - shoulder_z
    if abs(dz) > reach:
        return 0.0
    r_h = np.sqrt(max(reach ** 2 - dz ** 2, 0.0))

    lo = np.array([home[0] + profile["x_range"][0], home[1] + profile["y_range"][0]])
    hi = np.array([home[0] + profile["x_range"][1], home[1] + profile["y_range"][1]])

    tot = hit = 0
    for x in np.linspace(0.15, C.COURT_HALF_X, nx):
        for y in np.linspace(-C.COURT_HALF_Y, C.COURT_HALF_Y, ny):
            tot += 1
            qx = float(np.clip(x, lo[0], hi[0]))
            qy = float(np.clip(y, lo[1], hi[1]))
            if np.hypot(x - qx, y - qy) <= r_h:
                hit += 1
    return hit / tot


# ======================================================================
def make_incoming_traj(phys):
    """造一条"对方打过来"的真实轨迹（高远球，落在左机器人身前）。"""
    return physics.rollout(np.array([-1.5, 0.0, 2.2]),
                           np.array([6.0, 0.0, 3.0]), phys)


def main():
    phys = load_yaml(PROJECT_ROOT / "config" / "physics.yaml")
    chassis = load_yaml(PROJECT_ROOT / "config" / "chassis.yaml")
    arm = load_yaml(PROJECT_ROOT / "config" / "arm.yaml")
    prof = chassis["profiles"]["sponge"]
    reach_cfg = float(arm["link_length"])

    REACH_REAL = 0.28      # myCobot 280 M5 的最大工作半径
    home = np.asarray(C.ROBOT_HOME["left"], dtype=float)

    section("阶段 4 · 拦截落点规划 · 验收自检")
    print(f"  左机器人 home = {home.tolist()}")
    print(f"  chassis  : {prof}")
    print(f"  reach    : config/arm.yaml = {reach_cfg} m；实机 myCobot 280 = {REACH_REAL} m")
    print(f"  肩高     : constants.SHOULDER_HEIGHT = {C.SHOULDER_HEIGHT} m")

    planner = InterceptPlanner(prof, home, reach=reach_cfg,
                               shoulder_z=C.SHOULDER_HEIGHT,
                               traj_dt=phys["rollout_dt"],
                               height_band=(0.45, 1.10))

    traj = make_incoming_traj(phys)
    print(f"\n  来球轨迹：{len(traj)} 个点，"
          f"起点 {np.round(traj[0], 2).tolist()} → 终点 {np.round(traj[-1], 2).tolist()}")

    # ------------------------------------------------------------------
    section("【1】对真实来球给出拦截方案")
    # ------------------------------------------------------------------
    plan = planner.plan(traj, from_xy=home)
    ok_plan = plan is not None
    check("能给出拦截点", ok_plan,
          f"{plan}" if ok_plan else "返回 None")

    if ok_plan:
        check("拦截点在场地内且高于地面",
              C.on_court(plan.pos[0], plan.pos[1]) and plan.pos[2] > 0.1,
              f"pos = {np.round(plan.pos, 3).tolist()}")
        check("提前量为正（底盘来得及）", plan.margin > 0,
              f"t_hit={plan.t_hit:.3f}s，底盘需 {plan.travel_time:.3f}s，"
              f"提前量 {plan.margin:.3f}s")
        check("拦截点确实在臂的可达球面上",
              float(np.linalg.norm(
                  plan.pos - np.append(plan.chassis_target, C.SHOULDER_HEIGHT))) <= reach_cfg + 1e-6,
              f"肩→球距离 "
              f"{np.linalg.norm(plan.pos - np.append(plan.chassis_target, C.SHOULDER_HEIGHT)):.3f} m "
              f"≤ reach {reach_cfg} m")

    # ------------------------------------------------------------------
    section("【2】三个约束真的生效")
    # ------------------------------------------------------------------
    t_now = 0.5
    # ① 竖直超限
    p_high = np.array([2.5, 0.0, C.SHOULDER_HEIGHT + reach_cfg + 0.5])
    check("竖直超限 → 不可行",
          planner.check_point(p_high, home, t_now) is None,
          f"球高 {p_high[2]:.2f} m，肩高 {C.SHOULDER_HEIGHT}，超 reach {reach_cfg}")
    # ② 水平超限（球远在场地另一头）
    p_far = np.array([6.5, 0.0, C.SHOULDER_HEIGHT])
    check("水平超限 → 不可行",
          planner.check_point(p_far, home, t_now) is None,
          f"球在 x={p_far[0]}，底盘最远只能到 {planner.lim_hi[0]:.2f}")
    # ③ 来不及时
    p_ok = np.array([planner.lim_hi[0], 0.0, C.SHOULDER_HEIGHT + 0.2])
    check("正常点 + 时间充足 → 可行",
          planner.check_point(p_ok, home, 2.0) is not None)
    check("正常点 + 时间不够 → 不可行",
          planner.check_point(p_ok, home, 0.001) is None,
          "只给 1 ms，底盘根本来不及")

    # ------------------------------------------------------------------
    section("【3】够不到的球 → 返回 None（放球）")
    # 球飞向【对方场地】——左机器人的 x 最小只能到 1.0，根本追不到
    traj_away = physics.rollout(np.array([1.0, 0.0, 1.5]),
                                np.array([-9.0, 0.0, 1.0]), phys)
    check("球飞向对方场地（越跑越远）→ 够不到，返回 None",
          planner.plan(traj_away) is None,
          f"轨迹终点 x = {traj_away[-1, 0]:.2f}，底盘最左只能到 "
          f"{planner.lim_lo[0]:.2f}")

    # 臂短到 5 cm：可行点应该急剧减少
    p_short = InterceptPlanner(prof, home, reach=0.05,
                               shoulder_z=C.SHOULDER_HEIGHT,
                               traj_dt=phys["rollout_dt"],
                               height_band=(0.45, 1.10))
    n_short = p_short.feasible_count(traj)
    n_full = planner.feasible_count(traj)
    check("臂长从 0.90 缩到 0.05，可行点急剧减少（<30%）",
          n_short < n_full * 0.3,
          f"reach=0.90 时 {n_full} 个可行点，reach=0.05 时 {n_short} 个")

    # ------------------------------------------------------------------
    section("【4】底盘赶路时间估算")
    tt = planner.travel_time(np.array([2.5, 0.0]), np.array([2.5, 0.0]))
    check("原地不动 → 0 s", abs(tt) < 1e-9, f"{tt}")
    d = 0.5
    tt = planner.travel_time(np.array([0.0, 0.0]), np.array([d, 0.0]))
    a, v = prof["max_accel"], min(prof["max_vx"], prof["max_vy"])
    t_theory = 2 * np.sqrt(d / a) if d <= v * v / a else d / v + v / a
    check(f"移动 {d} m 的时间与梯形速度曲线一致",
          abs(tt - t_theory) < 1e-9, f"{tt:.4f} s（理论 {t_theory:.4f} s）")

    # ------------------------------------------------------------------
    section("【5】评分：优先选高度合适、提前量足、底盘少跑的点")
    # 如果评分生效，选中的点应该落在"舒服高度带"附近，且提前量不会太小
    if ok_plan:
        lo, hi = planner.height_band
        check("选中的拦截高度落在舒服区间附近",
              lo - 0.3 <= plan.pos[2] <= hi + 0.3,
              f"z = {plan.pos[2]:.3f} m（舒服区间 {lo}~{hi}）")
        n_feasible = planner.feasible_count(traj, from_xy=home)
        check("轨迹上有多个可行点可供挑选（说明评分真的在做取舍）",
              n_feasible >= 3, f"可行点 {n_feasible} / {len(traj)}")

    # ==================================================================
    section("★★ 实机参数影响分析（myCobot 280 M5）★★")
    # ==================================================================
    print("  实机参数：reach = 0.28 m、负载 250 g、重复精度 ±0.5 mm、6 自由度")
    print(f"  课程配置：reach = {reach_cfg} m")
    print()

    # ---------- A. 竖直可达范围 ----------
    print("  【A】竖直可达范围 = [肩高 − reach, 肩高 + reach]")
    print(f"  {'肩高(m)':>10}{'reach=0.90':>18}{'reach=0.28':>18}")
    print("  " + "-" * 46)
    for sz in (0.30, 0.80, 1.20, 1.50):
        z1 = (sz - reach_cfg, sz + reach_cfg)
        z2 = (sz - REACH_REAL, sz + REACH_REAL)
        print(f"  {sz:>10.2f}   [{z1[0]:>5.2f}, {z1[1]:>5.2f}] m"
              f"   [{z2[0]:>5.2f}, {z2[1]:>5.2f}] m")
    print()
    print("  → 肩高 0.30 m 时，即使 reach=0.90 也只能打到 z ≤ 1.20 m；")
    print("     而羽毛球正常击球高度在 1.2~2.2 m —— 所以【肩高必须抬高】。")

    # ---------- B. 场地覆盖率 ----------
    print()
    print("  【B】左半场覆盖率（底盘可以移动的前提下）")
    heights = (0.5, 1.0, 1.5, 2.0)
    print(f"  {'击球高度(m)':>12}{'reach=0.90,肩高0.30':>22}"
          f"{'reach=0.28,肩高0.30':>22}{'reach=0.28,肩高1.20':>22}")
    print("  " + "-" * 78)
    cov_table = []
    for z in heights:
        c1 = coverage_fraction(prof, home, reach_cfg, 0.30, z)
        c2 = coverage_fraction(prof, home, REACH_REAL, 0.30, z)
        c3 = coverage_fraction(prof, home, REACH_REAL, 1.20, z)
        cov_table.append((z, c1, c2, c3))
        print(f"  {z:>12.1f}{c1:>21.0%}{c2:>22.0%}{c3:>22.0%}")

    check("实机 reach=0.28 配 0.30 m 肩高，在 1.5 m 击球高度上完全无覆盖",
          coverage_fraction(prof, home, REACH_REAL, 0.30, 1.5) == 0.0,
          "这是最重要的影响：不是「差一点」，而是「完全打不到」")
    check("把肩高抬到 1.20 m 后，reach=0.28 也能覆盖 1.0~1.2 m 的击球高度",
          coverage_fraction(prof, home, REACH_REAL, 1.20, 1.0) > 0.0
          and coverage_fraction(prof, home, REACH_REAL, 1.20, 1.2) > 0.0,
          f"1.0 m 高度覆盖 "
          f"{coverage_fraction(prof, home, REACH_REAL, 1.20, 1.0):.0%}，"
          f"1.2 m 高度覆盖 "
          f"{coverage_fraction(prof, home, REACH_REAL, 1.20, 1.2):.0%}"
          f"（reach=0.28 时竖直可达范围是 [0.92, 1.48]）")

    # ---------- C. 用实机参数真正跑一次拦截 ----------
    print()
    print("  【C】用同样的来球轨迹，三种配置下的拦截结果")
    configs = [
        ("课程配置 reach=0.90, 肩高0.30", reach_cfg, 0.30),
        ("实机  reach=0.28, 肩高0.30", REACH_REAL, 0.30),
        ("实机+抬高 reach=0.28, 肩高1.20", REACH_REAL, 1.20),
    ]
    results = {}
    for name, r, sz in configs:
        pl = InterceptPlanner(prof, home, reach=r, shoulder_z=sz,
                              traj_dt=phys["rollout_dt"], height_band=(1.0, 1.8))
        p = pl.plan(traj, from_xy=home)
        results[name] = (pl, p)
        if p is None:
            print(f"    {name:<32} → 够不到，只能放球")
        else:
            print(f"    {name:<32} → 拦截于 {np.round(p.pos, 2).tolist()}，"
                  f"t={p.t_hit:.2f}s，提前量 {p.margin:.2f}s")

    check("抬高肩关节后，实机参数也能完成拦截",
          results["实机+抬高 reach=0.28, 肩高1.20"][1] is not None,
          "说明「reach 小」可以靠「肩更高 + 底盘跑位」来补偿")

    # ------------------------------------------------------------------
    if "--plot" in sys.argv:
        section("生成拦截规划图")
        make_plot(planner, traj, plan, prof, home, reach_cfg, REACH_REAL)

    # ------------------------------------------------------------------
    n_pass = sum(_results)
    n_all = len(_results)
    print()
    print("=" * 74)
    print(f"结果：{n_pass} / {n_all} 项通过")
    print("=" * 74)
    print("阶段 4 拦截规划验收通过 ✅" if n_pass == n_all else "存在未通过项 ❌")
    return 0 if n_pass == n_all else 1


# ======================================================================
def make_plot(planner, traj, plan, prof, home, reach_cfg, REACH_REAL):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (未安装 matplotlib，跳过绘图)")
        return

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(11.0, 10.0))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.6, 1.0, 1.0], hspace=0.42)
    ax1, ax2, ax3 = (fig.add_subplot(gs[i]) for i in range(3))

    # ---------- ① 来球轨迹 + 可行拦截点 ----------
    ax1.add_patch(plt.Rectangle((-C.COURT_HALF_X, -C.COURT_HALF_Y),
                                2 * C.COURT_HALF_X, 2 * C.COURT_HALF_Y,
                                fill=False, ec="k", lw=1.2))
    ax1.add_patch(plt.Rectangle(planner.lim_lo, *(planner.lim_hi - planner.lim_lo),
                                fill=True, fc="#3498db", alpha=0.12,
                                ec="#3498db", ls="--", label="左底盘可达范围"))
    ax1.plot(traj[:, 0], traj[:, 1], "-", lw=2.2, color="#2c3e50", label="来球轨迹")
    ax1.plot(traj[0, 0], traj[0, 1], "o", ms=8, color="#2c3e50")
    ax1.annotate("来球起点", (traj[0, 0], traj[0, 1]),
                 textcoords="offset points", xytext=(8, 8), fontsize=9)

    # 标出所有可行点
    feas = []
    for i in range(1, len(traj)):
        if planner.check_point(traj[i], home, i * planner.traj_dt) is not None:
            feas.append(traj[i])
    if feas:
        feas = np.array(feas)
        ax1.plot(feas[:, 0], feas[:, 1], ".", ms=4, color="#27ae60",
                 label=f"可行拦截点（{len(feas)} 个）")
    if plan is not None:
        ax1.plot(plan.pos[0], plan.pos[1], "*", ms=20, color="#f1c40f",
                 markeredgecolor="#7f6000", label="选中的拦截点", zorder=5)
        ax1.plot(plan.chassis_target[0], plan.chassis_target[1], "s", ms=10,
                 color="#c0392b", label="底盘目标位置", zorder=5)
        ax1.annotate(f"z={plan.pos[2]:.2f}m\nt={plan.t_hit:.2f}s\n提前量 {plan.margin:.2f}s",
                     (plan.pos[0], plan.pos[1]), textcoords="offset points",
                     xytext=(10, -40), fontsize=9, color="#7f6000")

    ax1.set_aspect("equal")
    ax1.set_xlabel("x (m)")
    ax1.set_ylabel("y (m)")
    ax1.set_title("拦截落点规划（俯视）")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8.5)

    # ---------- ② 覆盖率 vs 击球高度 ----------
    heights = np.linspace(0.2, 2.4, 23)
    home_l = np.asarray(C.ROBOT_HOME["left"])
    c1 = [coverage_fraction(prof, home_l, reach_cfg, 0.30, z, nx=40, ny=20) for z in heights]
    c2 = [coverage_fraction(prof, home_l, REACH_REAL, 0.30, z, nx=40, ny=20) for z in heights]
    c3 = [coverage_fraction(prof, home_l, REACH_REAL, 1.20, z, nx=40, ny=20) for z in heights]

    ax2.plot(heights, np.array(c1) * 100, "-", lw=2.4,
             label=f"课程配置  reach={reach_cfg}, 肩高 0.30")
    ax2.plot(heights, np.array(c2) * 100, "-", lw=2.4,
             label=f"实机  reach={REACH_REAL}, 肩高 0.30")
    ax2.plot(heights, np.array(c3) * 100, "--", lw=2.4,
             label=f"实机+抬高  reach={REACH_REAL}, 肩高 1.20")
    ax2.axvspan(1.2, 2.2, color="#f39c12", alpha=0.12)
    ax2.annotate("羽毛球常见击球高度", (1.7, 5), fontsize=9, color="#b9770e", ha="center")
    ax2.set_xlabel("击球高度 z (m)")
    ax2.set_ylabel("左半场覆盖率 (%)")
    ax2.set_title("臂长 reach 与肩高共同决定覆盖能力")
    ax2.grid(alpha=0.3)
    ax2.legend(loc="upper right", fontsize=9)
    ax2.set_ylim(-3, 105)

    # ---------- ③ 竖直可达范围条形图 ----------
    labels = ["reach=0.90\n肩高0.30", "reach=0.28\n肩高0.30", "reach=0.28\n肩高1.20"]
    lows = [0.30 - reach_cfg, 0.30 - REACH_REAL, 1.20 - REACH_REAL]
    highs = [0.30 + reach_cfg, 0.30 + REACH_REAL, 1.20 + REACH_REAL]
    for i, (lo, hi) in enumerate(zip(lows, highs)):
        ax3.barh(i, hi - lo, left=lo, height=0.5,
                 color=["#3498db", "#e74c3c", "#27ae60"][i], alpha=0.8)
        ax3.text((lo + hi) / 2, i, f"{lo:.2f} ~ {hi:.2f} m",
                 ha="center", va="center", fontsize=9.5, color="w", weight="bold")
    ax3.axvspan(1.2, 2.2, color="#f39c12", alpha=0.15)
    ax3.set_yticks(range(3))
    ax3.set_yticklabels(labels, fontsize=9.5)
    ax3.set_xlabel("竖直可达范围 z (m)")
    ax3.set_title("竖直可达范围对比（橙色带 = 羽毛球常见击球高度）")
    ax3.grid(alpha=0.3, axis="x")
    ax3.set_xlim(0, 2.5)

    out = PROJECT_ROOT / "tests" / "hit_plan_M4.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  已保存: {out}")


if __name__ == "__main__":
    sys.exit(main())
