"""Two independent controllers. Only reset/feeding may write plant state."""
from collections import deque

import mujoco as mj
import numpy as np

from perception import PerceptionPipeline
from physics import drag_coefficient
from .control import Player, contact_point, launch
from .diagnostics import Envelope
from .scene import SIDES, SIGN, build, settings


def opponent(side):
    return "left" if side == "right" else "right"


class Duel:
    def __init__(self, seed=1, config=None):
        self.cfg, self.phys, self.vision = settings() if config is None else config
        cfg = self.cfg
        self.dt = cfg["step_s"]
        self.h = 1/cfg["control_hz"]
        self.stride = round(self.h/self.dt)
        self.delay = round(cfg["latency_s"]/self.dt)
        if (self.delay < 0 or self.stride < 1 or self.vision["fps"]*self.dt > 1
                or not np.isclose(self.stride*self.dt, self.h)
                or not np.isclose(self.delay*self.dt, cfg["latency_s"])):
            raise ValueError("control period and latency must be multiples of physics step")
        self.model = build(cfg, self.phys)
        self.data = mj.MjData(self.model)
        self.kp, self.kv = [np.tile(cfg[k], 2) for k in ("kp", "kv")]
        self.limits = self.model.actuator_ctrlrange[:, 1]
        self.drag = .5*self.phys["air_density"]*np.pi*self.phys["radius"]**2
        self.shuttle = self.model.body("shuttle").id
        self.cork = self.model.geom("cork").id
        self.rng = np.random.default_rng(seed)
        self.score = dict.fromkeys(SIDES, 0)
        self.server = "left"
        self.round = 0

    def start(self, server=None, feed=None):
        self.round += 1
        self.server = server or self.server
        self.last = self.server
        self.crossed = False
        self.contacts = []
        self.crossings = []
        self.touch = None
        self.result = None
        self.ticks = self.frames = 0
        self.peak = np.zeros(12)
        self.envelope = Envelope()
        self.peak_torque = np.zeros(12)
        self.stop_geom = None
        self.saturated = 0
        self.packets = deque()
        self.cameras = {}
        self.players = {}
        self.capture_times = deque(maxlen=self.vision["delay_frames"]+1)
        d = self.data
        mj.mj_resetData(self.model, d)
        for side in SIDES:
            cam = PerceptionPipeline(self.vision)
            cam.rng = np.random.default_rng(self.rng.integers(2**32))
            self.cameras[side] = cam
            self.players[side] = Player(side, self.cfg, self.phys)
        self.players[opponent(self.server)].receive(self.rng)
        self.q = np.concatenate([p.home for p in self.players.values()])
        self.dq = np.zeros(12)
        self.ddq = np.zeros(12)
        d.qpos[:12] = self.q

        if feed is None:
            # External launcher above the serving side, never counted as a racket hit.
            end = contact_point(self.cfg)
            start = end * [-1, 1, 1] + [0, 0, .05]
            end += self.rng.uniform(-1, 1, 3)*self.cfg["feed_jitter"]
            vel = launch(start, end, self.cfg["flight_s"], self.phys)
            axes = [SIGN[self.server], SIGN[self.server], 1]
            feed = start*axes, vel*axes
        d.qpos[12:15], d.qvel[12:15] = feed
        self.feed = np.r_[feed[0], feed[1]].tolist()
        if np.linalg.norm(feed[1]) > 0:
            mj.mju_quatZ2Vec(d.qpos[15:19], -np.asarray(feed[1], dtype=float))
        mj.mj_forward(self.model, d)

    def _commands(self):
        d = self.data
        if self.frames <= d.time*self.vision["fps"] + 1e-8:
            self.frames += 1
            self.capture_times.append(d.time)
            for side, cam in self.cameras.items():
                self.players[side].observe(self.capture_times[0], cam.step(d.qpos[12:15]))
        if self.ticks % self.stride == 0:
            self.envelope.sample(d, self.cfg)
            commands = [player.command(d.time) for player in self.players.values()]
            self.packets.append((self.ticks+self.delay, np.concatenate([u[1] for u in commands])))
        if self.packets and self.packets[0][0] == self.ticks:
            _, velocity = self.packets.popleft()
            self.ddq = (velocity-self.dq)/self.h
        # Interpolate in the drive; gravity/Coriolis compensation is torque limited too.
        torque = self.kp*(self.q-d.qpos[:12]) + self.kv*(self.dq-d.qvel[:12]) + d.qfrc_bias[:12]
        d.ctrl[:] = np.clip(torque, -self.limits, self.limits)
        np.maximum(self.peak_torque, np.abs(d.ctrl), out=self.peak_torque)
        self.saturated += int(np.any(torque != d.ctrl))
        self.q += self.dt*(self.dq + .5*self.dt*self.ddq)
        self.dq += self.dt*self.ddq

    def _aerodynamics(self):
        d = self.data
        v = d.qvel[12:15]
        speed = np.linalg.norm(v)
        wrench = d.xfrc_applied[self.shuttle]
        wrench[:3] = -self.drag*drag_coefficient(speed, self.phys)*speed*v
        # Weathercock torque aligns the feather axis opposite the flight direction.
        # Body-local free-joint angular velocity -> world angular velocity.
        R = d.xmat[self.shuttle].reshape(3, 3)
        tail = R[:, 2]
        wrench[3:] = (np.cross(self.cfg["pressure_arm"]*tail, wrench[:3])
                      - self.cfg["angular_damping"]*(R @ d.qvel[15:18]))

    def _finish(self, reason, winner=None):
        if winner:
            self.score[winner] += 1
        self.result = dict(round=self.round, server=self.server, feed=self.feed,
                           winner=winner, reason=reason, score=self.score.copy(),
                           hits=len(self.contacts), contacts=self.contacts, crossings=self.crossings,
                           returns=sum(c["returned"] for c in self.contacts),
                           end_geom=self.stop_geom, bounds_mm=self.envelope.report(),
                           peak_torque_nm=self.peak_torque.tolist(), steps=self.ticks,
                           time=self.data.time, final_position=self.data.qpos[12:15].tolist(),
                           peak_deg_s=np.degrees(self.peak).tolist(), torque_clipped_steps=self.saturated)
        self.server = winner or opponent(self.server)
        return self.result

    def _contact(self, name):
        d = self.data
        self.stop_geom = name
        if name == "floor":
            x, y, _ = d.geom_xpos[self.cork]
            inside = abs(x) <= self.cfg["half_length"] and abs(y) <= self.cfg["half_width"]
            if not inside:
                return self._finish("out", opponent(self.last))
            return self._finish("landed", "right" if x > 0 else "left")
        if name == "net" or name.startswith("post"):
            return self._finish("net", opponent(self.last))
        side = name.split("_")[0]
        if name != side+"_face":
            return self._finish("body", opponent(side))
        self.stop_geom = None
        if self.touch == side:
            return
        if side == self.last or not self.crossed:
            return self._finish("double", opponent(side))
        self.touch = self.last = side
        self.crossed = False
        self.players[side].receiving = False
        st = self.players[side].stroke
        center = d.site(side+"_center").xpos
        diff = d.geom_xpos[self.cork]-center
        normal = d.site(side+"_center").xmat.reshape(3, 3)[:, 2]
        self.contacts.append(dict(side=side, t=d.time, pos=d.geom_xpos[self.cork].tolist(),
                                  returned=False, planned=st is not None,
                                  offset_m=float(np.linalg.norm(diff-normal*(diff @ normal))),
                                  timing_ms=1000*(d.time-st.time) if st else None,
                                  incoming=self.before.tolist()))

    def step(self):
        if self.result:
            return self.result
        d = self.data
        self._commands()
        self._aerodynamics()
        x = d.qpos[12]
        self.before = d.qvel[12:15].copy()
        mj.mj_step(self.model, d)
        self.ticks += 1
        np.maximum(self.peak, np.abs(d.qvel[:12]), out=self.peak)
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise RuntimeError(f"MuJoCo numerical failure at step {self.ticks}")
        if d.ncon:
            for c in d.contact:
                if self.cork not in c.geom:
                    self.stop_geom = [self.model.geom(i).name for i in c.geom]
                    return self._finish("collision")
                other = c.geom2 if c.geom1 == self.cork else c.geom1
                result = self._contact(self.model.geom(other).name)
                if result:
                    return result
        elif self.touch:
            self.contacts[-1]["outgoing"] = d.qvel[12:15].tolist()
            self.touch = None
            # Discard stale delayed frames containing the previous arc.
            self.cameras[opponent(self.last)].reset()
            self.players[opponent(self.last)].receive(self.rng)

        if x*SIGN[self.last] >= 0 > d.qpos[12]*SIGN[self.last]:
            if abs(d.qpos[13]) > self.cfg["half_width"]:
                return self._finish("outside_posts", opponent(self.last))
            self.crossings.append(dict(side=self.last, t=d.time, z=float(d.qpos[14])))
            if self.contacts:
                self.contacts[-1]["returned"] = True
            self.crossed = True
        if d.time >= self.cfg["max_rally_s"]:
            return self._finish("timeout")
        return None

    def play(self, **kwargs):
        self.start(**kwargs)
        while self.step() is None:
            pass
        return self.result
