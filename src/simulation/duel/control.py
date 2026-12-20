"""Vision-only interception and joint reference generation for the tabletop drill."""
from dataclasses import dataclass
from math import asin, atan2, cos, sin

import numpy as np

from physics import step
from .scene import HALF_FACE, SIGN


def propagate(state, dt, phys):
    # Short RK4 segments also work with negative dt, e.g. at a plane crossing.
    n = max(1, int(abs(dt) / .08) + 1)
    for _ in range(n):
        state = step(state, dt / n, phys)
    return state


def launch(p, target, duration, phys):
    """Velocity needed for a fixed flight time, using the common drag law."""
    v = (target-p) / duration
    v[2] += .5 * phys["gravity"] * duration
    for _ in range(3):
        end = propagate(np.r_[p, v], duration, phys)
        v += 1.15 * (target-end[:3]) / duration
    return v


def estimate(samples, phys):
    """Fit a ballistic arc to timestamped observations, compensating drag.

    Integrate acceleration twice over the *observation* times, then fit the
    remaining linear part again. Dropouts are gaps, not zero measurements.
    """
    series = np.asarray(samples)
    t = series[:, :1] - series[0, 0]
    y = series[:, 1:]
    dt = np.diff(t, axis=0)
    tc = t - t.mean()
    a = np.zeros_like(y)
    a[:, 2] = -phys["gravity"]
    for _ in range(4):
        dv = np.vstack((np.zeros(3), np.cumsum(.5*dt*(a[1:]+a[:-1]), axis=0)))
        dx = np.vstack((np.zeros(3), np.cumsum(.5*dt*(dv[1:]+dv[:-1]), axis=0)))
        linear = y - dx
        v = np.sum(tc*linear, axis=0) / np.sum(tc*tc) + dv
        speed = np.linalg.norm(v, axis=1, keepdims=True)
        cd = phys["cd_low"] + (phys["cd_high"]-phys["cd_low"])*np.exp(-speed/phys["transition_speed"])
        a = -.5*phys["air_density"]*np.pi*phys["radius"]**2/phys["mass"]*cd*speed*v
        a[:, 2] -= phys["gravity"]
    return np.r_[linear.mean(axis=0) + tc[-1]*v[0] + dx[-1], v[-1]]


def geometry(q, cfg):
    """J5 neutral. Local X points into the court. Return centre, normal and pivots."""
    a, b, c = np.cumsum(q[1:4])
    yaw = q[0]
    forward = np.array([cos(yaw), sin(yaw), 0])
    lateral = np.array([-sin(yaw), cos(yaw), 0])
    up = np.array([0., 0., 1.])

    def radial(angle):
        return cos(angle)*up - sin(angle)*forward

    j2 = np.array([-cfg["base_x"], .06462, .13156])
    j3 = j2 + .1104*radial(a)
    j4 = j3 + .096*radial(b) - .06462*lateral
    center = j4 + .07318*radial(c) + (.0486+cfg["tool_length"])*radial(c-np.pi/2)
    normal = radial(c)*cos(q[5]) - lateral*sin(q[5])
    return center, normal, (j2, j3, j4)


def contact_point(cfg):
    center, normal, _ = geometry(np.radians(cfg["strike_deg"]), cfg)
    return center + (cfg["cork_radius"]+HALF_FACE)*normal


@dataclass
class Stroke:
    time: float
    angles: np.ndarray
    rates: np.ndarray
    predicted: np.ndarray


def plan(samples, cfg, phys, target):
    """Solve for interception time, reflection normal and normal racket velocity.

    The restitution estimate ONLY plans the stroke. MuJoCo decides the outcome.
    """
    state = estimate(samples, phys)
    if state[3] > -.35:
        return None
    q = np.radians(cfg["strike_deg"])
    offset = cfg["cork_radius"] + HALF_FACE
    dz = contact_point(cfg)[2]-state[2]
    g = phys["gravity"]
    dt = (state[5]+np.sqrt(max(0, state[5]**2-2*g*dz))) / g
    if not 0 < dt < .7:
        return None
    ball = propagate(state, dt, phys)
    for _ in range(4):
        center, normal, _ = geometry(q, cfg)
        approach = ball[3:] @ normal
        if approach > -.45:
            return None
        delta = (offset - (ball[:3]-center) @ normal) / approach
        if abs(delta) > .2:
            return None
        dt += delta
        ball = propagate(ball, delta, phys)
        outgoing = launch(ball[:3], target, cfg["flight_s"], phys)
        impulse = outgoing - ball[3:]
        n = impulse / np.linalg.norm(impulse)
        # Share lateral corrections between base yaw and flange roll.
        q[0] = np.clip(q[0]+(ball[1]-center[1]-offset*n[1])/.36, -.13, .13)
        y = np.array([-sin(q[0]), cos(q[0]), 0])
        q[5] = -asin(np.clip(n @ y, -.25, .25))
        pitch = atan2(-n[0]*cos(q[0])-n[1]*sin(q[0]), n[2])
        q[3] = pitch - q[1]-q[2] + np.radians(cfg["pitch_trim_deg"])
    center, normal, joints = geometry(q, cfg)
    if np.linalg.norm(ball[:3]-center) > cfg["face_radius"] or dt <= 0:
        return None
    # Equal pitch rates. Evaluate the Jacobian at the predicted impact,
    # since edge strikes move faster than the centre.
    gain = sum(np.cross(-y, ball[:3]-pivot) @ normal for pivot in joints)
    e = cfg["restitution_estimate"]
    speed = (outgoing + e*ball[3:]) @ normal / (1+e)
    if gain < .25 or speed <= 0:
        return None
    rates = np.zeros(6)
    rates[1:4] = np.clip(speed / gain, .25, 1.75)
    return Stroke(samples[-1][0]+dt, q, rates, ball[:3])


class Player:
    """Generates bounded references at the host command rate, with transport delay."""
    def __init__(self, side, cfg, phys):
        self.cfg, self.phys = cfg, phys
        self.axes = np.array([-SIGN[side], -SIGN[side], 1])
        self.home = np.radians(cfg["strike_deg"]) - [0, .105, .105, .105, 0, 0]
        self.samples = []
        self.stroke = None
        self.receiving = False
        self.q, self.dq = self.home.copy(), np.zeros(6)
        self.limits = np.radians(cfg["limits_deg"])
        self.vmax = np.radians(cfg["max_deg_s"])
        self.period = 1/cfg["control_hz"]

    def receive(self, rng):
        self.receiving = True
        self.samples.clear()
        self.stroke = None
        self.target = contact_point(self.cfg) * [-1, 1, 1]
        self.target[:2] += rng.uniform(-1, 1, 2)*[self.cfg["target_depth"], self.cfg["target_width"]]

    def observe(self, stamp, measurement):
        if self.receiving and measurement is not None:
            self.samples.append([stamp, *(measurement*self.axes)])

    def command(self, now):
        """End of next interpolation interval. Replan until the final approach."""
        h = self.period
        t = now + self.cfg["latency_s"]
        # Waiting for ten detections at 30 Hz can leave <100 ms to swing.
        # Allow fewer points when the observed arc already spans 125 ms.
        enough_data = (len(self.samples) >= 10 or
                       len(self.samples) >= 5 and self.samples[-1][0]-self.samples[0][0] >= .125)
        if (self.receiving and enough_data
                and (self.stroke is None or self.stroke.time-t > .095)):
            candidate = plan(self.samples, self.cfg, self.phys, self.target)
            if candidate and .075 < candidate.time-t < .24:
                self.stroke = candidate

        st = self.stroke
        if st is None or t-st.time > .07:
            # Critically damped return to the ready pose.
            accel = 13**2 * (self.home-self.q) - 26*self.dq
        elif st.time-t < h:
            accel = (st.rates-self.dq) / h
        else:
            # Receding cubic Hermite segment from current reference to strike.
            r = st.time-t
            a = 6*(st.angles-self.q)/r**2 - (4*self.dq+2*st.rates)/r
            jerk = -12*(st.angles-self.q)/r**3 + 6*(self.dq+st.rates)/r**2
            accel = a + .5*h*jerk
        bound = self.cfg["max_accel_rad_s2"]
        vel = np.clip(self.dq+h*np.clip(accel, -bound, bound), -self.vmax, self.vmax)
        next_q = self.q+.5*h*(vel+self.dq)
        if (next_q < self.limits[:, 0]).any() or (next_q > self.limits[:, 1]).any():
            raise ValueError("planned trajectory exceeds joint limits")
        self.q = next_q
        self.dq = vel
        return self.q, self.dq
