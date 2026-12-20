"""Run the six-axis match from pipeline/match.py."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

from .diagnostics import Trace, workspace_audit
from .display import live, movie
from .match import Duel
from .scene import settings

REASON = {"out": "出界", "net": "触网", "double": "连击", "outside_posts": "绕网柱",
          "body": "击中拍柄或机身", "collision": "机械碰撞", "landed": "落地", "timeout": "超时"}


def output(path):
    path.parent.mkdir(exist_ok=True, parents=True)
    return path.open("w", encoding="utf8", newline="")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf8")
    parser = argparse.ArgumentParser(description="myCobot 280 M5 双机近网对打（纯仿真）")
    parser.add_argument("--rounds", type=int, default=5, help="最多回合数")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--mode", choices=("match", "rally"), default="match", help="计分对战 / 中路对练")
    parser.add_argument("--target-score", type=int, default=11)
    parser.add_argument("--speed", type=float, default=1, help="播放倍速")
    parser.add_argument("--report", type=Path, help="输出 JSON 比赛记录")
    parser.add_argument("--trace", type=Path, help="输出关节跟踪 CSV")
    screen = parser.add_mutually_exclusive_group()
    screen.add_argument("--view", action="store_true", help="实时窗口，空格暂停")
    screen.add_argument("--video", type=Path, help="导出 MP4，需要 ffmpeg")
    screen.add_argument("--headless", action="store_true", help="无窗口运行（默认）")
    args = parser.parse_args()
    if min(args.rounds, args.target_score) < 1 or not .05 <= args.speed <= 4:
        parser.error("回合数和目标分须为正，倍速范围 0.05 到 4")
    cfg, physics, vision = settings()
    if args.mode == "rally":
        cfg.update(target_depth=0, target_width=0)
    match = Duel(args.seed, (cfg, physics, vision))
    results = []
    print(f"myCobot 280 M5  双机近网  |  {args.mode}  |  seed {args.seed}")
    print("蓝方在左，橙方在右。球由外部喂入。触网判失分，超时不计分。")
    with ExitStack() as stack:
        trace = Trace(stack.enter_context(output(args.trace))) if args.trace else None
        frame = None
        if args.view:
            frame = stack.enter_context(live(match, args.speed))
        elif args.video:
            frame = stack.enter_context(movie(match, args.video, args.speed))
        for _ in range(args.rounds):
            match.start()
            count = 0
            while True:
                if trace and match.ticks % match.stride == 0:
                    trace.sample(match)
                if frame and (match.result or match.data.time >= count*args.speed/(60 if args.view else 30)):
                    if not frame():
                        break
                    count += 1
                if match.result:
                    break
                match.step()
            if not match.result:
                break
            r = match.result
            results.append(r)
            winner = {"left": "蓝方得分", "right": "橙方得分", None: "不计分"}[r["winner"]]
            print(f'第{match.round:2}局  {r["time"]:5.2f}s   触拍 {r["hits"]:2}   回击过网 {r["returns"]:2}'
                  f'   {REASON[r["reason"]]}，{winner}   {match.score["left"]} - {match.score["right"]}', flush=True)
            if max(match.score.values()) >= args.target_score or r["reason"] == "collision":
                break
    if not results:
        return
    audit = workspace_audit(results)
    peak = np.max([r["peak_deg_s"] for r in results])
    clipped = sum(r["torque_clipped_steps"] for r in results)/sum(r["steps"] for r in results)
    print(f'回击过网共 {sum(r["returns"] for r in results)} 次，关节峰值 {peak:.1f}°/s，'
          f'力矩限幅步数占 {clipped:.2%}')
    if peak > cfg["max_deg_s"]:
        print("警告：实际关节速度超过 URDF 标称值。")
    if audit["status"] == "outside":
        print("警告：仿真轨迹超出 hardware.yaml 的工作区。禁止直接在实机回放。")
    if args.report:
        with output(args.report) as f:
            json.dump(dict(seed=args.seed, mode=args.mode, mujoco=mj.__version__, config=cfg,
                           physics=physics, vision=vision, workspace=audit, rounds=results),
                      f, indent=2, ensure_ascii=False, allow_nan=False)
