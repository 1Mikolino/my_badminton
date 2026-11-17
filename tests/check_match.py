# -*- coding: utf-8 -*-
"""阶段 6 · 双人对战 —— 验收自检脚本

用法：
    python tests/check_match.py
    python tests/check_match.py --plot        # 生成对战统计图

验收内容：
    [1] 三种发球都合法（越过球网 + 落在对方半场）
    [2] 裁判判分逻辑正确（界内 / 界外 / 出界归属）
    [3] 比赛能完整跑完并给出比分（无卡死、无超时）
    [4] 确实发生过成功回球（来回击球）
    [5] 计分与回合记录一致、CSV 能导出
    [6] 全程数值健康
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
import serve as serve_mod
from referee import Referee
from pipeline.match import Match
from pipeline.train import write_csv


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
def net_height_at_crossing(traj):
    """球过 x=0 时的高度（线性插值）；没过网返回 nan。"""
    for i in range(1, len(traj)):
        if traj[i - 1, 0] * traj[i, 0] <= 0.0:
            x0, x1 = traj[i - 1, 0], traj[i, 0]
            a = x0 / (x0 - x1) if abs(x0 - x1) > 1e-12 else 0.0
            return float(traj[i - 1, 2] + a * (traj[i, 2] - traj[i - 1, 2]))
    return float("nan")


def main():
    phys = load_yaml(PROJECT_ROOT / "config" / "physics.yaml")
    pcfg = load_yaml(PROJECT_ROOT / "config" / "perception.yaml")
    prof = load_yaml(PROJECT_ROOT / "config" / "chassis.yaml")["profiles"]["sponge"]
    arm_cfg = load_yaml(PROJECT_ROOT / "config" / "arm.yaml")
    zones = load_yaml(PROJECT_ROOT / "config" / "target_zones.yaml")

    section("阶段 6 · 双人对战 · 验收自检")
    print(f"  球网高 {C.NET_HEIGHT:.3f} m，场地 ±{C.COURT_HALF_X} × ±{C.COURT_HALF_Y} m")
    print(f"  肩高 {C.SHOULDER_HEIGHT:.2f} m，reach {arm_cfg['link_length']} m")

    # ------------------------------------------------------------------
    section("【1】三种发球都合法")
    # ------------------------------------------------------------------
    for name in serve_mod.serve_names():
        for side in ("left", "right"):
            pos, vel = serve_mod.serve_state(name, side)
            traj = physics.rollout(pos, vel, phys)
            land = traj[-1]
            z_net = net_height_at_crossing(traj)
            other = "right" if side == "left" else "left"
            in_opponent = (land[0] < 0) if other == "right" else (land[0] > 0)
            ok = in_opponent and (z_net > C.NET_HEIGHT)
            check(f"{serve_mod.describe(name)}（{side} 发）合法", ok,
                  f"过网高度 {z_net:.2f} m（网高 {C.NET_HEIGHT}），"
                  f"落点 x={land[0]:.2f}")

    # ------------------------------------------------------------------
    section("【2】裁判判分逻辑")
    # ------------------------------------------------------------------
    r = Referee()
    cases = [
        ((2.0, 0.0, 0.0), "right", "right", "球落在左半场 → 右方得分"),
        ((-2.0, 0.0, 0.0), "left", "left", "球落在右半场 → 左方得分"),
        ((7.5, 0.0, 0.0), "left", "right", "左方打出界 → 右方得分"),
        ((0.0, 5.0, 0.0), "right", "left", "右方打出界 → 左方得分"),
    ]
    for landing, hitter, expect_winner, desc in cases:
        out = r.judge(landing, hitter)
        check(desc, out["winner"] == expect_winner,
              f"判胜方 {out['winner']}（{out['reason']}）")

    # ------------------------------------------------------------------
    section("【3】完整比赛")
    # ------------------------------------------------------------------
    N_ROUNDS = 10
    m = Match(phys, pcfg, prof, arm_cfg, zones, seed=7, target_score=99)
    summary = m.run_match(rounds=N_ROUNDS, verbose=False)

    total_points = sum(m.referee.score.values())
    total_hits = sum(h.get("hits", 0) for h in m.referee.history)
    print(f"  {N_ROUNDS} 个回合全部完成：比分 {m.referee.score_str()}")
    print(f"  总击球次数 {total_hits}，平均每回合 {total_hits / max(N_ROUNDS, 1):.2f} 拍")

    check(f"跑完了 {N_ROUNDS} 个回合", len(m.referee.history) == N_ROUNDS,
          f"记录 {len(m.referee.history)} 条")
    check("每个回合都判出了得分方（没有卡死/超时）",
          all(h.get("winner") in ("left", "right") for h in m.referee.history))
    check("比分之和 == 回合数（一回合一分）",
          total_points == len(m.referee.history),
          f"{total_points} 分 / {len(m.referee.history)} 回合")

    # ------------------------------------------------------------------
    section("【4】确实发生了成功回球")
    # ------------------------------------------------------------------
    rounds_with_hit = sum(1 for h in m.referee.history if h.get("hits", 0) >= 1)
    rate = rounds_with_hit / max(len(m.referee.history), 1)
    check("有回合打出了成功回球", total_hits >= 1,
          f"共 {total_hits} 次成功击球，覆盖 {rounds_with_hit} 个回合")
    check("成功回球率 ≥ 20%", rate >= 0.20,
          f"{rounds_with_hit}/{len(m.referee.history)} = {rate:.0%}")

    print()
    print("  回合明细：")
    for h in m.referee.history:
        serve = serve_mod.SERVE_TYPES[h["serve"]]["desc"]
        print(f"    回合 {h['rally']['id']:>2}：{serve:<6} 发 "
              f"击中 {h.get('hits', 0)} 拍 → {h['reason'][:20]}")

    # ------------------------------------------------------------------
    section("【5】记录与导出")
    # ------------------------------------------------------------------
    check("裁判历史包含每回合的发球类型与击球数",
          all(("serve" in h and "hits" in h) for h in m.referee.history))

    csv_rows = [{
        "round": h["rally"]["id"],
        "serve": h["serve"],
        "server": h["server"],
        "hits": h.get("hits", 0),
        "winner": h["winner"],
        "reason": h["reason"],
        "landing_x": round(float(h["landing"][0]), 3),
        "landing_y": round(float(h["landing"][1]), 3),
    } for h in m.referee.history]

    out_csv = PROJECT_ROOT / "tests" / "match_log.csv"
    write_csv(csv_rows, out_csv)
    check("回合记录已导出 CSV", out_csv.exists(),
          f"{out_csv}（{len(csv_rows)} 行）")

    # ------------------------------------------------------------------
    section("【6】数值健康")
    # ------------------------------------------------------------------
    ball_pos, _ = __import__("scene_setup").ball_state(m.data, m.model)
    check("比赛结束后球状态有限",
          bool(np.all(np.isfinite(ball_pos))),
          f"球位置 {np.round(ball_pos, 3).tolist()}")
    check("机器人没有漂出场地",
          all(abs(a.chassis.position[0]) <= C.COURT_HALF_X + 1.0
              for a in (m.left, m.right)),
          f"左 x={m.left.chassis.position[0]:.2f}，"
          f"右 x={m.right.chassis.position[0]:.2f}")

    # ------------------------------------------------------------------
    if "--plot" in sys.argv:
        section("生成对战统计图")
        make_plot(m)

    # ------------------------------------------------------------------
    n_pass = sum(_results)
    n_all = len(_results)
    print()
    print("=" * 74)
    print(f"结果：{n_pass} / {n_all} 项通过")
    print("=" * 74)
    print("阶段 6 双人对战验收通过 ✅" if n_pass == n_all else "存在未通过项 ❌")
    return 0 if n_pass == n_all else 1


# ======================================================================
def make_plot(m):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (未安装 matplotlib，跳过绘图)")
        return

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    hist = m.referee.history
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2))

    # ---------- ① 比分走势 ----------
    left_cum, right_cum = [], []
    l = r = 0
    for h in hist:
        if h["winner"] == "left":
            l += 1
        else:
            r += 1
        left_cum.append(l)
        right_cum.append(r)
    x = np.arange(1, len(hist) + 1)
    ax1.step(x, left_cum, where="post", lw=2.4, color="#3498db", label="左方")
    ax1.step(x, right_cum, where="post", lw=2.4, color="#e67e22", label="右方")
    ax1.set_xlabel("回合")
    ax1.set_ylabel("累计得分")
    ax1.set_title(f"比分走势（最终 {m.referee.score_str()}）")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper left", fontsize=10)

    # ---------- ② 每回合击球数 ----------
    hits = [h.get("hits", 0) for h in hist]
    serves = [serve_mod.SERVE_TYPES[h["serve"]]["desc"] for h in hist]
    colors = ["#3498db" if h["winner"] == "left" else "#e67e22" for h in hist]
    ax2.bar(x, hits, color=colors, alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{s}" for s in serves], rotation=30, fontsize=8)
    ax2.set_xlabel("回合（颜色=得分方，蓝=左 / 橙=右）")
    ax2.set_ylabel("该回合击球数")
    ax2.set_title(f"每回合对打拍数（平均 {np.mean(hits):.2f}）")
    ax2.grid(alpha=0.3, axis="y")

    fig.tight_layout()
    out = PROJECT_ROOT / "tests" / "match_M6.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  已保存: {out}")


if __name__ == "__main__":
    sys.exit(main())
