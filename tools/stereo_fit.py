"""Estimate the camera pair transform from stereo_capture corner records.

Usage: python tools/stereo_fit.py artifacts/stereo/SESSION
All inputs refer to unrotated sensor images. No arm coordinates are inferred.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-7)


def solve(grid, poses, size):
    # Use square pixels and a short distortion model for limited coverage.
    flags = (cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_ZERO_TANGENT_DIST |
             cv2.CALIB_FIX_K3 | cv2.CALIB_FIX_K2 | cv2.CALIB_USE_LU)
    obj = [grid] * len(poses)
    left, right = ([np.ascontiguousarray(p[i]) for p in poses] for i in range(2))
    intrinsics = []
    for data in [left, right]:
        _, k, d, _, _ = cv2.calibrateCamera(obj, data, size, None, None,
                                            flags=flags, criteria=CRITERIA)
        intrinsics.extend([k, d])
    return cv2.stereoCalibrateExtended(
        obj, left, right, *intrinsics, size, None, None,
        flags=flags | cv2.CALIB_USE_INTRINSIC_GUESS, criteria=CRITERIA)


def validate(grid, poses, result):
    _, a, da, b, db, r, t = result[:7]
    residuals, epi, xyzs = [], [], []
    for left, right in poses:
        u = cv2.undistortPoints(left, a, da).reshape(-1, 2)
        v = cv2.undistortPoints(right, b, db).reshape(-1, 2)
        h = cv2.triangulatePoints(np.eye(3, 4), np.c_[r, t], u.T, v.T)
        xyz = (h[:3] / h[3]).T
        xyzs.append(xyz)
        if np.any(xyz[:, 2] <= 0) or np.any((xyz @ r.T + t.T)[:, 2] <= 0):
            raise ValueError("Reconstructed grid behind a camera")
        # Check rigid shape using all distances including diagonals.
        i, j = np.triu_indices(len(grid), 1)
        residuals.extend(abs(np.linalg.norm(xyz[i]-xyz[j], axis=1) -
                             np.linalg.norm(grid[i]-grid[j], axis=1)))
        for raw, proj, k, d, rv, tv in [
                (left, xyz, a, da, np.zeros(3), np.zeros(3)),
                (right, xyz, b, db, cv2.Rodrigues(r)[0], t)]:
            xy, _ = cv2.projectPoints(proj, rv, tv, k, d)
            epi.extend(np.linalg.norm(xy.reshape(-1, 2)-raw, axis=1))
    return dict(distance_abs_mm_p50_p95=np.percentile(residuals, [50, 95]).tolist(),
                reprojection_px_p50_p95=np.percentile(epi, [50, 95]).tolist())


def fit(root, square_mm=None):
    meta = json.loads((root/'setup.json').read_text())
    size = tuple(meta['frame_size'])
    spacing = square_mm or meta['square_mm']
    cols, rows = meta['grid']
    grid = np.zeros((cols*rows, 3), np.float32)
    grid[:, :2] = np.mgrid[:cols, :rows].T.reshape(-1, 2)*spacing
    records = [json.loads(line) for line in (root/'pairs.jsonl').read_text().splitlines()]
    xy = np.array([x['corners_px'] for x in records], np.float32)
    if len(xy) < 12:
        raise ValueError(f'Only {len(xy)} poses. Collect more positions and orientations.')
    # Keep every fifth pose out of the initial fit for an independent check.
    ids = np.arange(len(xy))
    test = ids[ids % 5 == 4]
    train = ids[ids % 5 != 4]
    trial = solve(grid, xy[train], size)
    check = validate(grid, xy[test], trial)
    chosen = ids
    while True:
        result = solve(grid, xy[chosen], size)
        worst = result[-1].max(axis=1)
        if (worst.max() < max(1.2, 2.5*np.median(worst)) or
                len(chosen) <= max(12, 0.85*len(ids))):
            break
        chosen = np.delete(chosen, np.argmax(worst))
    rms, a, da, b, db, r, t = result[:7]
    data = dict(setup={**meta,'square_mm':spacing}, used_pairs=(chosen+1).tolist(),
                excluded_pairs=(np.setdiff1d(ids,chosen)+1).tolist(),
                side_K=a.tolist(), side_dist=da.flatten().tolist(),
                laptop_K=b.tolist(), laptop_dist=db.flatten().tolist(),
                R_side_to_laptop=r.tolist(), T_side_to_laptop_mm=t.flatten().tolist(),
                baseline_mm=float(np.linalg.norm(t)), rms_px=rms,
                per_pair_rms_px=result[-1].tolist(), validation_pairs=(test+1).tolist(),
                held_out=check, training=validate(grid,xy[chosen],result))
    path=root/f'candidate_{len(xy)}.json'
    path.write_text(json.dumps(data,indent=2,allow_nan=False))
    print(path)
    print('Used',len(chosen),'of',len(ids),'RMS px',rms,'baseline mm',data['baseline_mm'])
    print('Focal lengths',a[0,0],b[0,0],'holdout',check)
    return data


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('session', type=Path)
    ap.add_argument('--square-mm', type=float)
    args = ap.parse_args()
    fit(args.session, args.square_mm)

