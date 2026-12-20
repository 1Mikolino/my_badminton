# -*- coding: utf-8 -*-
"""默认命令行入口运行 duel 下的双机六轴仿真。

本文件的 Match 类保留给旧版训练测试与 --legacy，使用简化伸缩臂。

一次回合的流程：
    发球（按权重随机挑球路）
      ↓
    球飞向对方 → 对方感知/估计/规划 → 跑位 → 举拍 → 命中 → 回球
      ↓                                        ... 来回对打 ...
    球落地 → 裁判判分 → 下一回合
"""

import sys
from pathlib import Path

import numpy as np
import mujoco

# 让 agent / constants（src/simulation）与 hal（src）都可导入
_SIM_DIR = Path(__file__).resolve().parents[1]
_SRC_DIR = Path(__file__).resolve().parents[2]
for _p in (str(_SIM_DIR), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import constants as C
import scene_setup as S
import serve as serve_mod
from agent import SingleBallAgent
from hal import SimBackend
from referee import Referee


class Match:
    """一场双人对战。"""

    def __init__(self, phys, pcfg, prof, arm_cfg, zones, seed=0,
                 target_score=11, max_rally_time=6.0, hal=None):
        self.phys = phys
        # 硬件后端：不传就建一个 MuJoCo 仿真后端。
        # 旧版简化运动学不适用于真机。
        self.hal = SimBackend(phys, arm_cfg) if hal is None else hal
        self.model = self.hal.model          # 仅供可视化/调试
        self.data = self.hal.data

        self.dt = float(self.hal.dt)
        self.rng = np.random.default_rng(seed)
        self.max_rally_time = float(max_rally_time)

        self.left = SingleBallAgent(
            self.hal, "left", phys, pcfg, prof, arm_cfg, zones,
            rng=np.random.default_rng(seed + 1))
        self.right = SingleBallAgent(
            self.hal, "right", phys, pcfg, prof, arm_cfg, zones,
            rng=np.random.default_rng(seed + 2))

        self.referee = Referee(target_score=target_score)
        self.t = 0.0
        self.last_hitter = None
        self.server = None
        self.serve_pending = False
        self.rally = None
        self.rally_id = 0
        self.viewer = None            # 设了就会每步同步画面（--view）

    # ------------------------------------------------------------------
    def _cn(self, side):
        return "左" if side == "left" else "右"

    # ------------------------------------------------------------------
    def start_rally(self, server_side=None, serve_type=None):
        """发球，开始新的一回合。"""
        if server_side is None:
            server_side = self.server or ("left" if self.rng.random() < 0.5 else "right")
        if serve_type is None:
            serve_type = serve_mod.pick_serve_type(self.rng)

        pos, vel = serve_mod.serve_state(serve_type, server_side)
        self.hal.set_ball_state(pos, vel)

        self.left.rearm()
        self.right.rearm()

        self.rally_id += 1
        self.server = server_side
        self.last_hitter = server_side
        self.serve_pending = True          # 球还没过网前，发球方不要去够
        self.t = 0.0
        self.rally = {"id": self.rally_id, "serve": serve_type,
                      "serve_desc": serve_mod.describe(serve_type),
                      "server": server_side, "hits": []}
        return self.rally

    # ------------------------------------------------------------------
    def step(self):
        """走一个控制周期。返回 ('playing'|'point'|'timeout', 信息)。"""
        ball_pos, _ = self.hal.ball_state()

        # 球越过球网后，发球方恢复可动
        if self.serve_pending:
            receiver = "right" if self.server == "left" else "left"
            on_receiver_side = (ball_pos[0] < 0) if receiver == "right" else (ball_pos[0] > 0)
            if on_receiver_side:
                self.serve_pending = False

        allow = not self.serve_pending
        ev_l = self.left.step(ball_pos, self.t,
                              active=(allow or self.server != "left"))
        ev_r = self.right.step(ball_pos, self.t,
                               active=(allow or self.server != "right"))

        if ev_l.get("hit"):
            self._on_hit("left", ev_l)
        if ev_r.get("hit"):
            self._on_hit("right", ev_r)

        self.hal.step()
        self.t += self.dt

        if self.viewer is not None:
            self.viewer.sync()

        bp, _ = self.hal.ball_state()
        # ⚠️ 不能用 bp[2] < 0 判落地：球有半径，地面接触会把它托在 z ≈ 半径，
        #    永远到不了 0。用"球心高度 ≤ 半径"才等价于"球已经触地"。
        if bp[2] <= self.phys["radius"] + 2e-3:
            return "point", self._judge(bp)
        if self.t > self.max_rally_time:
            return "timeout", {"rally": self.rally}
        return "playing", None

    # ------------------------------------------------------------------
    def _on_hit(self, side, ev):
        other = self.right if side == "left" else self.left
        other.rearm()                     # 对手要为这一拍重新规划
        self.last_hitter = side
        if ev.get("return_ok"):
            self.rally["hits"].append({
                "side": side,
                "t": float(ev["t"]),
                "hit_pos": ev["hit_pos"],
                "speed": float(ev["speed"]),
                "elev_deg": float(ev["elev_deg"]),
                "zone": ev["zone"],
                "rack_err": float(ev["rack_err"]),
            })

    def _judge(self, landing_pos):
        info = {"rally": self.rally,
                "hits": len(self.rally["hits"]),
                "serve": self.rally["serve"],
                "server": self.rally["server"]}
        rec = self.referee.judge(landing_pos, self.last_hitter, info)
        self.server = rec["winner"]        # 得分的一方下一球发球
        return rec

    # ------------------------------------------------------------------
    def run_rally(self, server_side=None, serve_type=None,
                  max_steps=900, verbose=False):
        """打完一回合（一直 step 到判分为止）。"""
        self.start_rally(server_side, serve_type)
        if verbose:
            print(f"  回合 {self.rally_id}：{self._cn(self.server)}方发 "
                  f"{self.rally['serve_desc']}")

        for _ in range(max_steps):
            kind, info = self.step()
            if kind == "point":
                if verbose:
                    print(f"    → {info['reason']}；{self._cn(info['winner'])}方得分"
                          f"（对打 {info['hits']} 拍）")
                return info
            if kind == "timeout":
                if verbose:
                    print(f"    → 超时（对打 {len(self.rally['hits'])} 拍），不计分")
                return None
        return None

    # ------------------------------------------------------------------
    def run_match(self, rounds=10, verbose=True):
        """打若干回合。"""
        for _ in range(rounds):
            if self.referee.match_winner():
                break
            self.run_rally(verbose=verbose)
        return self.referee.summary()


# ======================================================================
def legacy_main():
    from config import load_yaml

    root = Path(__file__).resolve().parents[3]
    phys = load_yaml(root / "config" / "physics.yaml")
    pcfg = load_yaml(root / "config" / "perception.yaml")
    prof = load_yaml(root / "config" / "chassis.yaml")["profiles"]["sponge"]
    arm_cfg = load_yaml(root / "config" / "arm.yaml")
    zones = load_yaml(root / "config" / "target_zones.yaml")

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    view = "--view" in sys.argv
    rounds = 10
    if "--rounds" in sys.argv:
        rounds = int(sys.argv[sys.argv.index("--rounds") + 1])

    print("=" * 72)
    print("羽毛球双人对战仿真")
    if view:
        print("窗口模式：左键旋转 / 右键平移 / 滚轮缩放 / Space 暂停 / H 帮助")
        print("          关闭窗口即退出")
    print("=" * 72)

    m = Match(phys, pcfg, prof, arm_cfg, zones, seed=1, target_score=99)

    viewer = None
    if view:
        from mujoco import viewer as mjviewer
        viewer = mjviewer.launch_passive(m.model, m.data)
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:] = [0.0, 0.0, 1.0]
        viewer.cam.distance = 15.0
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -22.0
        m.viewer = viewer

    try:
        for i in range(rounds):
            if viewer is not None and not viewer.is_running():
                print("窗口已关闭，提前结束")
                break
            m.run_rally(verbose=True)
            print(f"    当前比分：{m.referee.score_str()}")
            if viewer is not None:
                # 回合间停 0.6 s，让人看清落点
                for _ in range(75):
                    if not viewer.is_running():
                        break
                    viewer.sync()
    finally:
        if viewer is not None:
            viewer.close()

    summary = m.referee.summary()
    print()
    print("-" * 72)
    print(f"最终比分：{m.referee.score_str()}")
    if summary["rounds"]:
        print(f"回合数 {summary['rounds']}，平均对打 {summary['avg_hits']:.1f} 拍，"
              f"最多 {summary['max_hits']} 拍，界内率 {summary['in_bounds_ratio']:.0%}")
    print("-" * 72)


def main():
    if "--legacy" in sys.argv:
        return legacy_main()
    from duel.cli import main as run_duel
    return run_duel()


if __name__ == "__main__":
    main()
