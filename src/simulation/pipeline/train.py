# -*- coding: utf-8 -*-
"""单球训练模式：连续发 N 个球给一个机器人，统计命中率。

和 match.py 共用同一套 Match（发球/裁判），只是固定发球方、
按三种球路轮流发，专门用来观察"这个机器人接不同球路的能力"。

用法：
    python src/simulation/pipeline/train.py
    python src/simulation/pipeline/train.py --balls 30
"""

import sys
from pathlib import Path

import numpy as np

_SIM_DIR = Path(__file__).resolve().parents[1]
if str(_SIM_DIR) not in sys.path:
    sys.path.insert(0, str(_SIM_DIR))

import serve as serve_mod
from pipeline.match import Match


def run_training(phys, pcfg, prof, arm_cfg, zones,
                 n_balls=12, receiver="left", seed=0, max_steps=900):
    """发 N 个球给 receiver，统计每球的命中情况和结果。"""
    server = "right" if receiver == "left" else "left"
    m = Match(phys, pcfg, prof, arm_cfg, zones, seed=seed)
    serve_cycle = serve_mod.serve_names()

    records = []
    for i in range(n_balls):
        serve_type = serve_cycle[i % len(serve_cycle)]
        m.start_rally(server_side=server, serve_type=serve_type)

        kind, info = "timeout", None
        for _ in range(max_steps):
            kind, info = m.step()
            if kind != "playing":
                break

        hits = len(m.rally["hits"])
        records.append({
            "ball": i + 1,
            "serve": serve_type,
            "serve_desc": serve_mod.describe(serve_type),
            "hits": hits,
            "outcome": kind,
            "reason": (info or {}).get("reason", ""),
        })

    hits = np.array([r["hits"] for r in records])
    stats = {
        "balls": n_balls,
        "receiver": receiver,
        "success": int(np.sum(hits >= 1)),
        "success_rate": float(np.mean(hits >= 1)),
        "avg_hits": float(hits.mean()),
        "by_serve": {},
    }
    for t in serve_cycle:
        sel = [r for r in records if r["serve"] == t]
        if sel:
            stats["by_serve"][serve_mod.describe(t)] = {
                "balls": len(sel),
                "success": sum(1 for r in sel if r["hits"] >= 1),
                "success_rate": float(np.mean([r["hits"] >= 1 for r in sel])),
            }
    return records, stats


def write_csv(records, path):
    """把每球结果导出成 CSV。"""
    import csv
    path = Path(path)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)
    return path


# ======================================================================
def main():
    from config import load_yaml

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    root = Path(__file__).resolve().parents[3]
    phys = load_yaml(root / "config" / "physics.yaml")
    pcfg = load_yaml(root / "config" / "perception.yaml")
    prof = load_yaml(root / "config" / "chassis.yaml")["profiles"]["sponge"]
    arm_cfg = load_yaml(root / "config" / "arm.yaml")
    zones = load_yaml(root / "config" / "target_zones.yaml")

    n_balls = 12
    if "--balls" in sys.argv:
        n_balls = int(sys.argv[sys.argv.index("--balls") + 1])

    print("=" * 72)
    print(f"单球训练模式：连续发 {n_balls} 球给【左】机器人")
    print("=" * 72)

    records, stats = run_training(phys, pcfg, prof, arm_cfg, zones,
                                  n_balls=n_balls, receiver="left")

    print(f"\n{'#':>3}{'球路':<10}{'命中':>6}{'结果':<26}")
    print("-" * 50)
    for r in records:
        print(f"{r['ball']:>3}{r['serve_desc']:<10}{r['hits']:>6}  {r['reason'][:24]:<24}")

    print()
    print("-" * 72)
    print(f"成功率 {stats['success']}/{stats['balls']} "
          f"= {stats['success_rate']:.0%}，平均对打 {stats['avg_hits']:.1f} 拍")
    print("分球路统计：")
    for name, s in stats["by_serve"].items():
        print(f"  {name}: {s['success']}/{s['balls']} = {s['success_rate']:.0%}")
    print("-" * 72)

    out = write_csv(records, root / "tests" / "train_log.csv")
    print(f"每球记录已导出：{out}")


if __name__ == "__main__":
    main()
