"""Replay a logged image-zone event through the M5 kinematics model, never real motion."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import yaml
import mujoco as mj

from check_m5_fk import build, settings, flange_mm

ROOT = Path(__file__).resolve().parents[1]


def replay(snapshot, log):
    cfg = yaml.safe_load((ROOT / 'config/hardware.yaml').read_text(encoding='utf8'))
    q = np.asarray(snapshot['angles_deg'], float)
    pos = np.asarray(snapshot['coords'], float)[:3]
    if q.shape != (6,) or pos.shape != (3,) or not np.isfinite(np.r_[q,pos]).all():
        raise ValueError('Incomplete pose')
    if snapshot['state'] != [1, 0, 0]:
        raise ValueError('Expected powered, locked and stationary arm')
    events = re.findall(r'^ENTRY (\d+) \((\d+), (\d+)\)$', log, re.M)
    if not events:
        raise ValueError('No recorded zone entry')
    event, u, v = map(int, events[-1])
    sim, physics, _ = settings()
    model = build(sim, physics)
    data = mj.MjData(model)
    # Small joint-space excursion only. Pixels cannot supply XYZ or depth.
    trajectory = np.tile(q, (61,1))
    trajectory[:,0] += 3*np.sin(np.linspace(0, np.pi, len(trajectory)))**2
    limits = cfg['limits']
    if np.any(trajectory < limits['angles_min']) or np.any(trajectory > limits['angles_max']):
        raise ValueError('Outside joint limits')
    contacts = {}
    path = []
    for angles in trajectory:
        path.append(flange_mm(model, data, angles))
        for c in data.contact:
            key = ' / '.join(model.geom(g).name for g in c.geom)
            contacts[key] = min(contacts.get(key, 0.), float(c.dist * 1000))
    path = np.asarray(path)
    ws = cfg['workspace']
    lo, hi = [np.array([ws[f'{axis}_{key}'] for axis in 'xyz']) for key in ('min','max')]
    margin = cfg['soft_margin_mm']
    box_ok = bool(ws['enabled'] and np.all(path >= lo+margin) and np.all(path <= hi-margin))
    return dict(mode='simulation_only',event=event,trigger_pixel=[u,v],snapshot=snapshot,
                allow_motion=cfg['allow_motion'],hardware_commands_sent=0,
                model_tool='simulated racket, not actual gripper',
                min_contact_distance_mm=contacts,flange_in_workspace=box_ok,
                start_fk_error_mm=float(np.linalg.norm(pos-path[0])),
                excursion_mm=float(np.max(np.linalg.norm(path-path[0],axis=1))),
                return_error_mm=float(np.linalg.norm(path[-1]-path[0])),
                simulated_j1_deg=trajectory[:,0].tolist(),simulated_flange_mm=path.tolist())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('pose',type=Path)
    ap.add_argument('events',type=Path)
    ap.add_argument('output',type=Path)
    a = ap.parse_args()
    result = replay(json.loads(a.pose.read_text()), a.events.read_text())
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False))
    print({k:v for k,v in result.items() if not k.startswith('simulated_')})

