"""Run with python tests/check_duel.py. No serial port, display or external downloads."""
from pathlib import Path
import sys
import unittest

import mujoco as mj
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/simulation"))

from duel.scene import SIDES, settings
from duel.match import Duel
from duel.control import geometry, propagate
from duel.diagnostics import workspace_audit


def flange_fk(q):
    """Independent product of physical-axis rotations from the M5 dimension diagram."""
    def rotation(axis, angle):
        c, s = np.cos(angle), np.sin(angle)
        R = np.eye(3)
        i, j = (axis+1) % 3, (axis+2) % 3
        R[i, i] = R[j, j] = c
        R[i, j], R[j, i] = -s, s
        return R

    R = rotation(2, q[0]) @ rotation(1, -q[1])
    p = np.array([0., 0., 131.56]) + 110.4*R[:, 2]
    R = R @ rotation(1, -q[2])
    p += 96*R[:, 2] - 64.62*R[:, 1]
    R = R @ rotation(1, -q[3])
    p += 73.18*R[:, 2]
    R = R @ rotation(2, q[4]) @ rotation(0, q[5])
    p += 48.6*R[:, 0]
    return p, np.column_stack((-R[:, 1], -R[:, 2], R[:, 0]))


class CheckDuel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.game = Duel()

    def setUp(self):
        self.game.start("left")

    def test_m5_dimensions_and_limits(self):
        m = self.game.model
        self.assertEqual(m.nu, 12)
        self.assertEqual(m.nq, 19)
        self.assertEqual(m.nv, 18)
        hw = yaml.safe_load((ROOT/"config/hardware.yaml").read_text(encoding="utf8"))["limits"]
        np.testing.assert_allclose(np.degrees(m.jnt_range[:12]),
                                   np.tile(np.array([hw["angles_min"], hw["angles_max"]]).T, (2, 1)))
        for side in SIDES:
            self.assertAlmostEqual(m.body_subtreemass[m.body(side+"_base").id], .855)
        self.assertAlmostEqual(m.body_subtreemass[m.body("shuttle").id], .005)
        self.assertEqual(self.game.data.ncon, 0)

    def test_fk_and_racket_in_both_bases(self):
        m, d = self.game.model, self.game.data
        rng = np.random.default_rng(5)
        for i in range(33):
            q = rng.uniform(*m.jnt_range[:6].T) if i else np.zeros(6)
            d.qpos[:12] = np.tile(q, 2)
            mj.mj_forward(m, d)
            expected, R = flange_fk(q)
            for side in SIDES:
                b, f = d.body(side+"_base"), d.site(side+"_flange")
                transform = b.xmat.reshape(3, 3).T
                np.testing.assert_allclose(1000*transform @ (f.xpos-b.xpos), expected, atol=1e-7)
                np.testing.assert_allclose(transform @ f.xmat.reshape(3, 3), R, atol=1e-9)
        q = np.radians(self.game.cfg["strike_deg"])
        d.qpos[6:12] = q
        mj.mj_forward(m, d)
        position, normal, _ = geometry(q, self.game.cfg)
        site = d.site("right_center")
        np.testing.assert_allclose(position, site.xpos, atol=1e-9)
        np.testing.assert_allclose(normal, site.xmat.reshape(3, 3)[:, 2], atol=1e-9)

    def test_flight_consistent_with_predictor(self):
        game = self.game
        initial = np.array(game.feed)
        for _ in range(round(.35/game.dt)):
            self.assertIsNone(game.step())
        predicted = propagate(initial, game.data.time, game.phys)
        self.assertLess(np.linalg.norm(game.data.qpos[12:15]-predicted[:3]), .001)
        self.assertEqual(len(game.contacts), 0)

    def test_physical_returns_are_alternating_and_bounded(self):
        game = Duel(seed=1)
        game.start()
        impulses = []
        while game.step() is None:
            d = game.data
            if d.ncon:
                force = np.zeros(6)
                mj.mj_contactForce(game.model, d, 0, force)
                impulses.append(force[0] * game.dt)
            self.assertTrue(np.all(np.abs(d.ctrl) <= game.limits))
        r = game.result
        self.assertGreater(sum(impulses), .01)
        self.assertGreaterEqual(r["returns"], 2)
        self.assertEqual(r["returns"]+1, len(r["crossings"]))
        self.assertLess(max(r["peak_deg_s"]), game.cfg["max_deg_s"])
        self.assertEqual(sum(r["score"].values()), 1)
        for i, c in enumerate(r["contacts"]):
            self.assertEqual(c["side"], SIDES[(i+1) % 2])
            self.assertTrue(c["planned"])
            if c["returned"]:
                self.assertLess(c["incoming"][0]*c["outgoing"][0], 0)
        self.assertIn("rim", r["bounds_mm"])
        self.assertIn("status", workspace_audit([r]))

    def test_net_and_out_are_real_misses(self):
        for player, sign in zip(SIDES, (1, -1)):
            net = self.game.play(server=player, feed=([.1*sign, 0, .21], [-2*sign, 0, 0]))
            self.assertEqual((net["reason"], net["hits"]), ("net", 0))
            self.assertNotEqual(net["winner"], player)
            out = self.game.play(server=player, feed=([.32*sign, .5, .15], [0, 0, -1]))
            self.assertEqual(out["reason"], "out")
            self.assertNotEqual(out["winner"], player)

    def test_no_detections_no_swing(self):
        cfg, phys, vision = settings()
        vision["detection_prob"] = 0
        game = Duel(config=(cfg, phys, vision))
        game.start()
        while game.step() is None:
            self.assertTrue(all(player.stroke is None for player in game.players.values()))
        self.assertEqual(game.result["returns"], 0)

    def test_slow_camera_starts_planning_before_ten_detections(self):
        cfg, phys, vision = settings()
        vision["fps"] = 30
        game = Duel(seed=1, config=(cfg, phys, vision))
        game.start()
        player = game.players["right"]
        while not player.stroke and game.data.time < .4:
            self.assertIsNone(game.step())
        self.assertIsNotNone(player.stroke)
        self.assertLess(len(player.samples), 10)
        self.assertGreaterEqual(game.data.time-player.samples[-1][0], 2/30-game.dt)
        while not game.contacts and game.data.time < .65:
            self.assertIsNone(game.step())
        self.assertTrue(game.contacts)

    def test_overload_rejected(self):
        cfg, phys, vision = settings()
        cfg["tool_kg"] = .251
        with self.assertRaises(ValueError):
            Duel(config=(cfg, phys, vision))

    def test_no_score_for_timeout(self):
        cfg, phys, vision = settings()
        cfg["max_rally_s"] = .05
        game = Duel(config=(cfg, phys, vision))
        r = game.play()
        self.assertEqual(r["reason"], "timeout")
        self.assertEqual(sum(game.score.values()), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
