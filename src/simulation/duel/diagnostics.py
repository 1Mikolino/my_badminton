"""Read-only diagnostics; never connect to the robot or enable motion."""
import csv

import numpy as np
import yaml

from .scene import ROOT, SIDES


class Envelope:
    """Bounds of both players in their own bases, sampled at the host rate."""
    def __init__(self):
        self.bounds = {name: np.array([[np.inf]*3, [-np.inf]*3])
                       for name in ("flange", "rim")}

    def _extend(self, name, point, width=0):
        box = self.bounds[name]
        box[0] = np.minimum(box[0], point-width)
        box[1] = np.maximum(box[1], point+width)

    def sample(self, data, cfg):
        for side in SIDES:
            base = data.body(side+"_base")
            rotation = base.xmat.reshape(3, 3).T
            flange = data.site(side+"_flange")
            head = data.site(side+"_center")
            normal = rotation @ head.xmat.reshape(3, 3)[:, 2]
            reach = cfg["face_radius"]*np.sqrt(np.maximum(0, 1-normal**2)) + .0034
            self._extend("flange", rotation @ (flange.xpos-base.xpos))
            self._extend("rim", rotation @ (head.xpos-base.xpos), reach)

    def report(self):
        return {name: (box*1000).round(2).tolist() for name, box in self.bounds.items()}


def workspace_audit(rounds):
    """Compare sampled envelopes with the old hardware file, never infer safety."""
    ws = yaml.safe_load((ROOT/"config/hardware.yaml").read_text(encoding="utf8"))["workspace"]
    if not ws.get("enabled") or any(ws.get(f"{axis}_{edge}") is None
                                    for axis in "xyz" for edge in ("min", "max")):
        return {"status": "unconfigured"}
    box = np.array([[ws[f"{axis}_{edge}"] for axis in "xyz"] for edge in ("min", "max")])
    outside = []
    for part in ("flange", "rim"):
        bounds = np.array([r["bounds_mm"][part] for r in rounds])
        if (bounds[:, 0] < box[0]).any() or (bounds[:, 1] > box[1]).any():
            outside.append(part)
    return {"status": "outside" if outside else "sampled_inside", "outside": outside,
            "workspace_mm": box.tolist()}


class Trace:
    """Log measurements and references, not commands for replay on hardware."""
    def __init__(self, file):
        self.writer = csv.writer(file)
        fields = ["round", "t_s", "ball_x_m", "ball_y_m", "ball_z_m"]
        for side in SIDES:
            for quantity in ("actual_deg", "reference_deg", "deg_s", "torque_nm"):
                fields.extend(f"{side}_j{i}_{quantity}" for i in range(1, 7))
        self.writer.writerow(fields)

    def sample(self, match):
        d = match.data
        row = [match.round, d.time, *d.qpos[12:15]]
        for section in (slice(0, 6), slice(6, 12)):
            row.extend(np.degrees(d.qpos[section]))
            row.extend(np.degrees(match.q[section]))
            row.extend(np.degrees(d.qvel[section]))
            row.extend(d.actuator_force[section])
        self.writer.writerow(np.round(row, 7))
