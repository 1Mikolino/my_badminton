# -*- coding: utf-8 -*-
"""按视觉目标击打（关节空间插值版）。

为什么不用笛卡尔换算：
    笛卡尔方案要先解决"像素 → 底座坐标"的换算，而换算里最难处理的是
    末端夹爪的长度和姿态——夹爪沿工具轴伸出，姿态一变偏移方向就变。
    更危险的是：笛卡尔目标由我算出来，我不确定那个姿态下机械臂会不会
    折到自己身上（2026.11.25 就是这么撞到 J3 的），固件也不做自碰撞检测。

    所以改成**关节空间插值**：你教的每个点都记下当时六个关节角，
    运行时在已教姿态之间按像素距离加权混合，得到一个新的关节目标。
    插值结果是你亲手摆过的姿态的凸组合 ⇒ 天然落在安全姿态附近；
    而且完全不用管夹爪长度、工具偏移、姿态一致性。

工作原理：
    1) 教 4 个点（tools/teach_point.py --record）：每点记录 像素 + 六关节角
    2) 运行时检测物体像素，用最近 k 个点的距离倒数加权，混合出关节角
    3) send_angles 下发

用法：
    python tools/hit_by_vision.py               # 只看：检测到物体后算出目标姿态，不动
    python tools/hit_by_vision.py --go          # 移过去（慢速），并回报实际到位情况
    python tools/hit_by_vision.py --swing       # 先退一步再挥过去（下一步再开放）

注意：教点和运行时必须挂同一个末端工具（夹爪/拍子），否则姿态对应的物理位置会变。
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "simulation"))
sys.path.insert(0, str(ROOT / "src"))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from config import load_yaml

POINTS = ROOT / "config" / "vision_points.json"


def _ask(prompt):
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        sys.exit("非交互环境或已中断：没有做任何操作。")


def load_points():
    if not POINTS.exists():
        sys.exit(f"没有 {POINTS.name}，先教几个点：python tools/teach_point.py --record")
    data = json.loads(POINTS.read_text(encoding="utf-8"))
    pts = [p for p in data.get("points", []) if p.get("angles_deg")]
    if len(pts) < 3:
        sys.exit(f"只有 {len(pts)} 个点带关节角（需要 ≥3，建议 4）。"
                 f"重新教一次：tools/teach_point.py --record")
    P = np.array([p["pixel"] for p in pts], float)
    Q = np.array([p["angles_deg"] for p in pts], float)
    C = np.array([p["arm_mm"] for p in pts], float)
    return pts, P, Q, C


def blend_pose(P, Q, C, uv, k=3):
    """按像素距离倒数加权，混合出关节角和预测法兰位置。"""
    d = np.linalg.norm(P - uv, axis=1)
    k = min(k, len(d))
    idx = np.argsort(d)[:k]
    w = 1.0 / (d[idx] ** 2 + 1e-3)
    w = w / w.sum()

    ref = Q[idx[0]]                                    # 以最近点为参考解缠角度
    Qk = np.array([ref + ((Q[i] - ref + 180.0) % 360.0 - 180.0) for i in idx])
    q = (w[:, None] * Qk).sum(axis=0)
    c = (w[:, None] * C[idx]).sum(axis=0)
    return q, c, idx, w, float(d[idx[0]])


def detect(cfg_vision, save_png=None):
    """抓一帧，取面积最大的橙黄色斑块。"""
    import cv2
    lo = np.array(cfg_vision.get("hsv_low", [8, 90, 80]), dtype=np.uint8)
    hi = np.array(cfg_vision.get("hsv_high", [40, 255, 255]), dtype=np.uint8)
    min_area = float(cfg_vision.get("min_area_px", 600))
    index = int(cfg_vision.get("index", 1))

    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
    if not cap.isOpened():
        sys.exit(f"打不开摄像头索引 {index}")
    for _ in range(40):
        cap.read()
        time.sleep(0.02)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None, None

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lo, hi)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blobs = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        (x, y), r = cv2.minEnclosingCircle(c)
        blobs.append((float(x), float(y), float(r), float(area)))
    if not blobs:
        return None, frame
    blobs.sort(key=lambda b: -b[3])
    if save_png is not None:
        b = blobs[0]
        cv2.circle(frame, (int(b[0]), int(b[1])), int(b[2]), (0, 0, 255), 2)
        cv2.putText(frame, f"({b[0]:.0f},{b[1]:.0f})",
                    (int(b[0]) + 8, int(b[1]) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imwrite(str(save_png), frame)
    return blobs[0], frame


def main():
    ap = argparse.ArgumentParser(description="按视觉目标击打（关节空间插值）")
    ap.add_argument("--go", action="store_true", help="真的移过去（慢速）")
    ap.add_argument("--k", type=int, default=3, help="用最近几个点插值（默认 3）")
    ap.add_argument("--speed", type=int, default=12, help="速度 1~100（默认 12，慢）")
    ap.add_argument("--yes", action="store_true", help="跳过人工确认")
    args = ap.parse_args()

    cfg = load_yaml(ROOT / "config" / "hardware.yaml")
    cfg_vision = dict(cfg.get("camera", {}))
    cfg_vision.update(cfg.get("vision", {}) or {})
    cfg_vision.setdefault("index", 1)

    pts, P, Q, C = load_points()
    print("=" * 66)
    print("按视觉目标击打（关节空间插值）")
    print("=" * 66)
    print(f"  已教 {len(pts)} 个点：")
    for i, p in enumerate(pts):
        print(f"    #{i} 像素 {p['pixel']} → 关节 "
              f"{np.round(p['angles_deg'], 1).tolist()}°  法兰 {p['arm_mm']} mm")

    got, _ = detect(cfg_vision, save_png=ROOT / "tests" / "target_now.png")
    if got is None:
        sys.exit("  ✗ 相机里没找到橙黄色物体。")
    u, v, r, area = got
    uv = np.array([u, v], float)
    print(f"\n  检测到物体：像素 ({u:.1f}, {v:.1f})  半径 {r:.0f}px  面积 {area:.0f}")

    q, c, idx, w, d_near = blend_pose(P, Q, C, uv, k=args.k)
    print(f"\n  最近的教学点距离 {d_near:.0f} px"
          + ("（超出已教区域，精度会下降）" if d_near > 120 else ""))
    print(f"  参与插值: {[(int(i), round(float(ww), 2)) for i, ww in zip(idx, w)]}")
    print(f"  插值出目标关节: {np.round(q, 1).tolist()}°")
    print(f"  预测法兰位置:   {np.round(c, 1).tolist()} mm（教点位置的加权平均）")

    # 关节限位检查（用 pymycobot 的权威表）
    try:
        from pymycobot.error import RobotLimit
        lim = RobotLimit().robot_limit["MyCobot280"]
        jlo = np.asarray(lim["angles_min"], float)
        jhi = np.asarray(lim["angles_max"], float)
        bad = (q < jlo) | (q > jhi)
        if np.any(bad):
            print(f"\n  ✗ 插值结果超出关节限位：")
            for j in range(6):
                if bad[j]:
                    print(f"      J{j + 1} = {q[j]:.1f}°  限位 {jlo[j]:.0f}~{jhi[j]:.0f}")
            print("  这说明目标像素落在教点区域之外，插值跑偏了。需要多教几个点。")
            sys.exit(1)
        print("  ✓ 关节角都在限位内")
    except ImportError:
        pass

    if not args.go:
        print("\n  （只算不动；加 --go 才会移动）")
        return 0

    print(f"\n  ⚠ 即将把机械臂移到上面的关节目标（速度 {args.speed}）。")
    if not args.yes and _ask("  确认移动？输入 MOVE ：") != "MOVE":
        return 0

    import pymycobot as pm
    mc = pm.MyCobot280(str(cfg["port"]), str(cfg["baud"]),
                       timeout=float(cfg.get("timeout", 0.5)))
    try:
        before = mc.get_angles()
        print(f"  移动前关节: {np.round(before, 1).tolist() if isinstance(before, list) else before}")
        mc.send_angles(q.tolist(), args.speed)
        time.sleep(1.0)
        after = mc.get_angles()
        got_c = mc.get_coords()
        print(f"  移动后关节: {np.round(after, 1).tolist() if isinstance(after, list) else after}")
        if isinstance(after, list) and len(after) == 6:
            err = np.abs(np.asarray(after, float) - q)
            print(f"  关节到位误差: 最大 {err.max():.2f}°")
        if isinstance(got_c, list) and len(got_c) == 6:
            print(f"  实际法兰: {np.round(got_c[:3], 1).tolist()} mm")
            print(f"  与预测差: {np.round(np.asarray(got_c[:3]) - c, 1).tolist()} mm")
        print("\n  看一眼夹爪是不是到了物体位置。到了 → 插值可用，再加上挥击。")
        return 0
    finally:
        mc.close()


if __name__ == "__main__":
    sys.exit(main())
