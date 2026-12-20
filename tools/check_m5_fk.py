"""Offline FK cross-check against measured flange positions, no robot connection."""
import argparse
import csv
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/simulation"))
from duel.scene import build, settings


def flange_mm(model, data, angles_deg):
    angles = np.radians(angles_deg)
    lo, hi = model.jnt_range[:6].T
    if angles.shape != (6,) or not np.all((angles >= lo) & (angles <= hi)):
        raise ValueError("expected six finite joint angles inside M5 limits")
    data.qpos[:6] = angles
    mj.mj_forward(model, data)
    base = data.body("left_base")
    return 1000*base.xmat.reshape(3, 3).T @ (data.site("left_flange").xpos-base.xpos)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--angles", type=float, nargs=6, help="J1 through J6, degrees")
    source.add_argument("--csv", type=Path, help="j1,j2,j3,j4,j5,j6,x_mm,y_mm,z_mm")
    args = parser.parse_args()
    cfg, physics, _ = settings()
    model = build(cfg, physics)
    data = mj.MjData(model)
    if args.angles:
        print("flange xyz (mm)", flange_mm(model, data, args.angles).round(3))
        return
    errors = []
    with args.csv.open(encoding="utf-8-sig", newline="") as f:
        for i, row in enumerate(csv.DictReader(f), 2):
            try:
                predicted = flange_mm(model, data, [float(row[f"j{k}"]) for k in range(1, 7)])
                measured = np.array([float(row[key+"_mm"]) for key in "xyz"])
                if not np.isfinite(measured).all():
                    raise ValueError("non-finite measurement")
            except (KeyError, TypeError, ValueError) as exc:
                parser.error(f"invalid input at line {i}: {exc}")
            errors.append(predicted-measured)
    if not errors:
        parser.error("no measurements")
    distance = np.linalg.norm(errors, axis=1)
    print("samples", len(distance), "mean simulated - measured (mm)", np.mean(errors, axis=0).round(3))
    print(f"3D RMS {np.sqrt(np.mean(distance**2)):.3f} mm, max {distance.max():.3f} mm "
          f"at record {distance.argmax()+1}")


if __name__ == "__main__":
    main()
