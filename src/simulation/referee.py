# -*- coding: utf-8 -*-
"""裁判：判定每球得分、记录回合。

简化规则：
    · 球落在界内 → 落在谁的半场，谁丢分
    · 球落在界外 → 最后击球的人丢分
    · 先到 target 分者胜
"""

import numpy as np

import constants as C


_CN = {"left": "左", "right": "右", None: "（无人）"}


class Referee:
    def __init__(self, target_score=11):
        self.target_score = int(target_score)
        self.score = {"left": 0, "right": 0}
        self.history = []

    # ------------------------------------------------------------------
    def judge(self, landing_pos, last_hitter, rally_info=None):
        """球落地后判定。返回 dict(winner, loser, reason, in_bounds, ...)。"""
        x, y, _z = (float(v) for v in landing_pos)
        in_bounds = (abs(x) <= C.COURT_HALF_X + 1e-9
                     and abs(y) <= C.COURT_HALF_Y + 1e-9)
        landed_side = "left" if x > 0 else "right"

        if in_bounds:
            loser = landed_side
            reason = f"球落在{_CN[landed_side]}方半场"
        else:
            loser = last_hitter if last_hitter is not None else landed_side
            reason = f"出界（{_CN[last_hitter]}方最后击球）"

        winner = "right" if loser == "left" else "left"
        self.score[winner] += 1

        rec = {
            "winner": winner, "loser": loser, "reason": reason,
            "in_bounds": in_bounds,
            "landing": np.asarray(landing_pos, dtype=float).copy(),
            "last_hitter": last_hitter,
        }
        if rally_info:
            rec.update(rally_info)
        self.history.append(rec)
        return rec

    # ------------------------------------------------------------------
    def match_winner(self):
        """达到目标分的一方获胜；还没到返回 None。"""
        for side in ("left", "right"):
            if self.score[side] >= self.target_score:
                return side
        return None

    def score_str(self):
        return f"左 {self.score['left']} : {self.score['right']} 右"

    def summary(self):
        if not self.history:
            return {"rounds": 0}
        hits = [h.get("hits", 0) for h in self.history]
        return {
            "rounds": len(self.history),
            "left": self.score["left"],
            "right": self.score["right"],
            "avg_hits": float(np.mean(hits)),
            "max_hits": int(np.max(hits)),
            "in_bounds_ratio": float(np.mean([h["in_bounds"] for h in self.history])),
        }

    def reset(self):
        self.score = {"left": 0, "right": 0}
        self.history.clear()


if __name__ == "__main__":
    # 简单的判定自测
    r = Referee()
    cases = [
        ((2.0, 0.0, 0.0), "right", "球落在左半场 → 右得分"),
        ((-2.0, 0.0, 0.0), "left", "球落在右半场 → 左得分"),
        ((7.5, 0.0, 0.0), "left", "出界且左最后击球 → 右得分"),
        ((0.0, 5.0, 0.0), "right", "y 出界且右最后击球 → 左得分"),
    ]
    for landing, hitter, desc in cases:
        out = r.judge(landing, hitter)
        print(f"  {desc:<28} → 胜方 {out['winner']}（{out['reason']}）")
