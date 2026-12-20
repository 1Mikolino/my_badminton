"""Controlled perturbations of the simulator, with identical initial feeds per seed."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/simulation"))
from duel.match import Duel
from duel.scene import settings


def evaluate(name, args):
    cfg, phys, camera = settings()
    if name == "camera_30hz":
        camera.update(fps=30)
    elif name == "known_60ms":
        cfg.update(latency_s=.06)
    elif name == "tool_90g":
        cfg.update(tool_kg=.09)
    elif name == "softer_contact":
        cfg.update(contact_damping=cfg["contact_damping"]*1.3)
    cfg["max_rally_s"] = args.seconds
    game = Duel(config=(cfg, phys, camera))
    if name == "extra_40ms":
        # Hidden from the planner; the expected delay remains 20 ms.
        game.delay += round(.04/game.dt)
    elif name == "drag_plus_15pct":
        game.drag *= 1.15
    rows = []
    for seed in range(args.seed, args.seed+args.count):
        game.rng = np.random.default_rng(seed)
        r = game.play(server="left")
        rows.append(dict(seed=seed, feed=r["feed"], hits=r["hits"], returns=r["returns"],
                         end=r["reason"], peak_deg_s=max(r["peak_deg_s"]),
                         clipping=r["torque_clipped_steps"]/r["steps"]))
    summary = dict(name=name, first_return=sum(row["returns"] >= 1 for row in rows),
                   both_return=sum(row["returns"] >= 2 for row in rows),
                   mean_returns=sum(row["returns"] for row in rows)/len(rows),
                   ends=dict(Counter(row["end"] for row in rows)),
                   peak_deg_s=max(row["peak_deg_s"] for row in rows),
                   mean_clipping=sum(row["clipping"] for row in rows)/len(rows))
    print(json.dumps(summary), flush=True)
    return dict(summary=summary, runs=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--output", type=Path, default=Path("artifacts/sweep.json"))
    args = parser.parse_args()
    if args.count < 1 or not np.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("count and seconds must be positive and finite")
    cases = ["nominal", "camera_30hz", "extra_40ms", "known_60ms",
             "tool_90g", "softer_contact", "drag_plus_15pct"]
    results = [evaluate(name, args) for name in cases]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(dict(seconds=args.seconds, cases=results), indent=2), encoding="utf8")
