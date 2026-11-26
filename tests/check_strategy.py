# -*- coding: utf-8 -*-
"""回球目标策略基准：比较原远角策略与中路优先策略。

只在 MuJoCo 仿真中运行，不连接硬件，也不输出或覆盖比赛日志。
用法：python tests/check_strategy.py
"""

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "simulation"))

from config import load_yaml
from pipeline.match import Match


def run(zones, seed):
    phys = load_yaml(PROJECT_ROOT / "config" / "physics.yaml")
    pcfg = load_yaml(PROJECT_ROOT / "config" / "perception.yaml")
    profile = load_yaml(PROJECT_ROOT / "config" / "chassis.yaml")["profiles"]["sponge"]
    arm = load_yaml(PROJECT_ROOT / "config" / "arm.yaml")
    match = Match(phys, pcfg, profile, arm, zones, seed=seed, target_score=99)
    summary = match.run_match(rounds=10, verbose=False)
    return summary, match.referee.history


def main():
    tuned = load_yaml(PROJECT_ROOT / "config" / "target_zones.yaml")
    baseline = {"zones": {name: tuned["zones"][name]
                          for name in ("far_left", "far_right")}}
    baseline_avg, tuned_avg = [], []
    baseline_max, tuned_max = [], []
    tuned_in_bounds = []

    print("MuJoCo 回球策略对比（5 个固定种子 × 每种策略 10 回合）")
    for seed in range(5):
        old, _ = run(baseline, seed)
        new, history = run(tuned, seed)
        baseline_avg.append(old["avg_hits"])
        tuned_avg.append(new["avg_hits"])
        baseline_max.append(old["max_hits"])
        tuned_max.append(new["max_hits"])
        tuned_in_bounds.extend(h["in_bounds"] for h in history)
        print(f"  seed {seed}: 原策略 {old['avg_hits']:.2f} 拍/回合 "
              f"(最多 {old['max_hits']})；新策略 {new['avg_hits']:.2f} "
              f"(最多 {new['max_hits']})")

    old_mean = float(np.mean(baseline_avg))
    new_mean = float(np.mean(tuned_avg))
    old_max = max(baseline_max)
    new_max = max(tuned_max)
    in_bounds = float(np.mean(tuned_in_bounds)) if tuned_in_bounds else 0.0
    print(f"  汇总：平均 {old_mean:.2f} → {new_mean:.2f} 拍/回合；"
          f"最高 {old_max} → {new_max} 拍；新策略界内率 {in_bounds:.0%}")

    checks = {
        "平均对打至少提升 0.05 拍/回合": new_mean >= old_mean + 0.05,
        "最高连续对打拍数有所提高": new_max > old_max,
        "新策略回球全部落在界内": in_bounds == 1.0,
    }
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print(f"结果：{sum(checks.values())}/{len(checks)} 项通过")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
