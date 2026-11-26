# -*- coding: utf-8 -*-
"""像素 → 机械臂坐标 的标定（"触碰标定"）。

思路：物体放在桌面上（一个平面），把机械臂末端**碰到物体**，此刻
  · 相机给出物体的像素坐标 (u, v)
  · 机械臂给出末端的底座坐标 (x, y, z)
这两个就是一对对应点。收 4 对，就能拟合出 pixel → (x, y) 的仿射变换。
以后物体放在平面上的任意位置，都能从像素算出机械臂该去的坐标。

为什么用仿射而不是完整单应：工作区只有 20×20 cm，仿射在这个尺度上够用，
而且 4 个点拟合 6 个未知数还有 2 个自由度做残差检查。

用法（分两步，中间你自己动手）：

    1) 每个位置跑一次，记录一对：
         python tools/teach_point.py --record
       （需要：机械臂通电且屏幕选了 USB UART；末端已经碰到物体）

    2) 收满 4 对之后拟合并写入配置：
         python tools/teach_point.py --fit
         python tools/teach_point.py --show      # 只看不写

记录文件：config/vision_points.json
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
        sys.exit("非交互环境或已中断：没有记录任何东西。")


def detect_object(cfg_vision, save_png=None):
    """抓一帧并找最大的橙黄色斑块。返回 (u, v, r, area) 或 None。"""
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
    for _ in range(40):                     # 自动曝光预热
        cap.read()
        time.sleep(0.02)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None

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
        return None
    blobs.sort(key=lambda b: -b[3])
    if save_png is not None:
        cv2.putText(frame, f"({blobs[0][0]:.0f},{blobs[0][1]:.0f})",
                    (int(blobs[0][0]) + 8, int(blobs[0][1]) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.circle(frame, (int(blobs[0][0]), int(blobs[0][1])),
                   int(blobs[0][2]), (0, 0, 255), 2)
        cv2.imwrite(str(save_png), frame)
    return blobs[0] + (len(blobs),)


def read_arm():
    """读末端位姿（法兰参考点）。返回 (xyz_mm, 姿态_deg)。

    ⚠ get_coords() 是**法兰参考点**，不含末端夹爪：固件不知道挂了什么。
    触碰标定记的正是这个法兰位置，所以夹爪长度天然被吸收进去；
    但前提是每次标定/挥击时**姿态一致**——夹爪沿工具轴伸出，
    姿态变了偏移方向就变了。所以这里把姿态也记下来做一致性检查。
    """
    from pymycobot import MyCobot280
    cfg = load_yaml(ROOT / "config" / "hardware.yaml")
    mc = MyCobot280(str(cfg["port"]), str(cfg["baud"]),
                    timeout=float(cfg.get("timeout", 0.5)))
    try:
        if mc.is_power_on() != 1:
            sys.exit("机械臂没有应答或未使能：开机 → 屏幕选 USB UART → 等 Atom ok。")
        c = mc.get_coords()
        if not isinstance(c, (list, tuple)) or len(c) < 6:
            sys.exit(f"读不到末端位姿（{c!r}），检查屏幕模式。")
        return np.asarray(c[:3], float), np.asarray(c[3:6], float)
    finally:
        mc.close()


def cmd_record(cfg_vision):
    import cv2

    print("=" * 66)
    print("记录一组标定点")
    print("=" * 66)
    print("  前提：机械臂通电（USB UART / Atom ok），并且**末端已经碰到物体**。")

    xyz, orient = read_arm()
    print(f"\n  ① 法兰参考点: {np.round(xyz, 1).tolist()} mm")
    print(f"     末端姿态  : {np.round(orient, 1).tolist()}°")
    print("     （注意：固件报的是**法兰**位置，不含夹爪；触碰标定会自动吸收夹爪长度，"
          "但要求各点姿态一致）")
    lo, hi = np.array([-100, -100, 50.0]), np.array([100, 100, 405.0])
    if np.any(xyz[:2] < lo[:2]) or np.any(xyz[:2] > hi[:2]):
        print("  ⚠ 这个点在你设定的 ±100 mm 工作区之外——"
              "记录下来也没法用它挥击（安全盒会拒绝）。")
        print("    建议把物体放到工作区内再标。")

    png = ROOT / "tests" / "teach_shot.png"
    got = detect_object(cfg_vision, save_png=png)
    if got is None:
        sys.exit("  ✗ 没检测到橙黄色物体。检查：物体在画面里吗、颜色够艳吗、"
                 "config/hardware.yaml 的 vision 阈值合适吗")
    u, v, r, area, nblobs = got
    print(f"  ② 物体像素: ({u:.1f}, {v:.1f})  半径 {r:.1f}px  面积 {area:.0f}px²"
          f"  （共 {nblobs} 个候选，取最大）")
    print(f"     标注图: {png}")

    data = {"points": []}
    if POINTS.exists():
        data = json.loads(POINTS.read_text(encoding="utf-8"))
    data.setdefault("points", []).append({
        "pixel": [round(u, 2), round(v, 2)],
        "arm_mm": [round(float(vv), 2) for vv in xyz],
        "orient_deg": [round(float(vv), 2) for vv in orient],
        "radius_px": round(r, 2),
        "area_px2": round(area, 1),
    })
    POINTS.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    print(f"\n  ✓ 已记录第 {len(data['points'])} 个点 → {POINTS.name}")
    if len(data["points"]) < 4:
        print(f"  还需要 {4 - len(data['points'])} 个点（至少 4 个才能拟合）。")
        print("  做法：把物体挪到另一个位置（尽量分散，别都挤在一起），"
              "再把末端碰上去，重跑 --record")
    else:
        print("  已够 4 个点，可以跑：python tools/teach_point.py --fit")


AUTO_OFFSETS = [(-55.0, 0.0), (0.0, 55.0), (55.0, 0.0), (0.0, -55.0)]


def _append_point(pixel, xyz, orient, r, area, angles=None):
    data = {"points": []}
    if POINTS.exists():
        data = json.loads(POINTS.read_text(encoding="utf-8"))
    item = {
        "pixel": [round(float(pixel[0]), 2), round(float(pixel[1]), 2)],
        "arm_mm": [round(float(v), 2) for v in xyz],
        "orient_deg": [round(float(v), 2) for v in orient],
        "radius_px": round(float(r), 2),
        "area_px2": round(float(area), 1),
    }
    if angles is not None:
        # 记录关节角：以后可以完全绕开笛卡尔/工具偏移，直接在关节空间插值
        item["angles_deg"] = [round(float(v), 2) for v in angles]
    data.setdefault("points", []).append(item)
    POINTS.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    return len(data["points"])


def cmd_auto(cfg_vision, speed=10):
    """方法二（改）：围绕**当前位姿**做小偏移，每步先确认再动。

    第一版是绝对坐标 + 固定姿态，机械臂为了保持姿态去够远处的点，
    手腕折回来撞到了 J3（固件不做自碰撞检测）。现在改成：
      · 只在你当前位姿附近 ±55 mm 移动（不是去远处）
      · 每一步**先问、再动**，你可以跳过任何一步
      · 姿态保持当前值（不经手掰，所以一致性有保证）
    """
    from pymycobot import MyCobot280
    from hal.safety import WorkspaceNotConfigured, check_workspace

    cfg = load_yaml(ROOT / "config" / "hardware.yaml")
    mc = MyCobot280(str(cfg["port"]), str(cfg["baud"]),
                    timeout=float(cfg.get("timeout", 0.5)))
    try:
        if mc.is_power_on() not in (0, 1):
            sys.exit("机械臂没有应答：开机 → 屏幕选 USB UART → 等 Atom ok。")
        c = mc.get_coords()
        if not isinstance(c, (list, tuple)) or len(c) < 6:
            sys.exit(f"读不到位姿（{c!r}）。")
        x0, y0, z0 = float(c[0]), float(c[1]), float(c[2])
        orient = [float(c[3]), float(c[4]), float(c[5])]

        ws = cfg.get("workspace", {}) or {}
        def clamp(v, lo, hi):
            return max(lo, min(hi, v))

        targets = []
        for dx, dy in AUTO_OFFSETS:
            tx = clamp(x0 + dx, ws.get("x_min", -100.0), ws.get("x_max", 100.0))
            ty = clamp(y0 + dy, ws.get("y_min", -100.0), ws.get("y_max", 220.0))
            targets.append((tx, ty))

        print("=" * 66)
        print("方法二：围绕当前位姿来回移动，你把物体送过去")
        print("=" * 66)
        print(f"  当前法兰: ({x0:+.1f}, {y0:+.1f}, {z0:+.1f}) mm"
              f"  姿态 {np.round(orient, 1).tolist()}°")
        print(f"  只在当前位置附近 ±55 mm 走 4 个点（z 和姿态都不变）：")
        for i, (tx, ty) in enumerate(targets):
            print(f"    点{i + 1}: ({tx:+.0f}, {ty:+.0f})")

        pts = {f"点{i + 1}": (tx, ty, z0) for i, (tx, ty) in enumerate(targets)}
        try:
            lo, hi = check_workspace(cfg, pts)
        except (WorkspaceNotConfigured, ValueError) as e:
            sys.exit(f"\n✗ {e}")
        print(f"  安全盒: {np.round(lo, 1).tolist()} ~ {np.round(hi, 1).tolist()} ✓")
        print()
        print("  ⚠ 开始前请确认：当前姿态下夹爪没有贴着机身（J3/腕部不相碰）。")
        print("    如果现在这个姿态本身就很挤，先松开（自由模式）把它摆开一点再跑。")

        for i, (tx, ty) in enumerate(targets):
            print(f"\n  ── 第 {i + 1}/4 点 目标 ({tx:+.0f}, {ty:+.0f}) ──")
            ans = _ask("  移到这个点吗？（回车=移动 / 输入 n 跳过 / q 退出）")
            if ans.lower() == "q":
                print("  已退出。")
                break
            if ans.lower() == "n":
                print("  跳过这一点。")
                continue
            mc.send_coords([tx, ty, z0, orient[0], orient[1], orient[2]], speed, 1)
            time.sleep(0.4)
            now = mc.get_coords()
            print(f"  已到位: 法兰 ({now[0]:+.1f}, {now[1]:+.1f}, {now[2]:+.1f}) mm")
            _ask("  把物体贴到夹爪上（保持不动），按回车记录……")

            png = ROOT / "tests" / f"teach_auto_{i + 1}.png"
            got = detect_object(cfg_vision, save_png=png)
            if got is None:
                print("  ✗ 没检测到橙黄色物体，跳过这一点。")
                print(f"    看看 {png} 为什么没认出来。")
                continue
            u, v, r, area, _ = got
            c2 = mc.get_coords()
            ang = mc.get_angles()
            xyz = [float(c2[0]), float(c2[1]), float(c2[2])]
            orient2 = [float(c2[3]), float(c2[4]), float(c2[5])]
            n = _append_point((u, v), xyz, orient2, r, area,
                              ang if isinstance(ang, list) and len(ang) == 6 else None)
            print(f"  物体像素 ({u:.0f}, {v:.0f}) → 法兰 "
                  f"({xyz[0]:+.1f}, {xyz[1]:+.1f}, {xyz[2]:+.1f})  [第 {n} 点]")

        print("\n  回到起始位置……")
        mc.send_coords([x0, y0, z0, orient[0], orient[1], orient[2]], speed, 1)
        time.sleep(0.4)
        print("  完成。检查记录的姿态一致性：python tools/teach_point.py --show")
        return 0
    finally:
        mc.close()


def cmd_show(fit_only=False):
    if not POINTS.exists():
        sys.exit("还没有记录任何点。先跑 --record。")
    data = json.loads(POINTS.read_text(encoding="utf-8"))
    pts = data.get("points", [])
    print(f"共 {len(pts)} 个点：")
    for i, p in enumerate(pts):
        o = p.get("orient_deg")
        tail = f"  姿态 {np.round(o, 1).tolist()}°" if o else ""
        print(f"  #{i}: 像素 {p['pixel']}  →  法兰 {p['arm_mm']} mm{tail}")

    # 姿态一致性检查：夹爪沿工具轴伸出，姿态变了偏移方向就变了
    orients = [np.asarray(p["orient_deg"], float) for p in pts
               if p.get("orient_deg")]
    if len(orients) >= 2:
        O = np.array(orients)
        spread = float(np.max(np.ptp(O, axis=0)))
        print(f"\n姿态一致性：各点姿态最大差异 {spread:.1f}°")
        if spread > 10.0:
            print("  ⚠ 姿态差异偏大。夹爪是从法兰沿工具轴伸出去的，姿态一变，")
            print("    那段偏移的方向就变了，标定误差会被掺进来。")
            print("    建议各点尽量保持同样的末端姿态再重标。")
        else:
            print("  ✓ 姿态基本一致，夹爪偏移方向一致，标定可信。")

    if len(pts) < 3:
        return
    A, res = _fit(pts, fit_only)
    print(f"\n仿射变换（像素 → 手臂 x,y；单位 mm）：")
    print(f"  x = {A[0][0]:+.4f}·u {A[0][1]:+.4f}·v {A[0][2]:+.1f}")
    print(f"  y = {A[1][0]:+.4f}·u {A[1][1]:+.4f}·v {A[1][2]:+.1f}")
    print(f"  平面高度 z = {np.mean([p['arm_mm'][2] for p in pts]):.1f} mm")
    print(f"  残差（拟合后各点误差）: {np.round(res, 2).tolist()} mm")
    if len(pts) >= 4:
        print(f"  最大残差 {np.max(res):.1f} mm")
        if np.max(res) > 15:
            print("  ⚠ 残差偏大：可能是某个点的手工定位不准，或物体放在了不同高度的面上。")
    return A


def _fit(pts, fit_only):
    P = np.array([p["pixel"] for p in pts], float)
    W = np.array([p["arm_mm"][:2] for p in pts], float)
    M = np.column_stack([P, np.ones(len(P))])          # (N,3)
    A, *_ = np.linalg.lstsq(M, W, rcond=None)          # (3,2)
    A = A.T                                            # (2,3)
    pred = M @ A.T
    res = np.linalg.norm(pred - W, axis=1)
    return A, res


def cmd_fit(force=False):
    """拟合并写入。质量不达标就**拒绝写入**（除非 --force）。"""
    if not POINTS.exists():
        sys.exit("还没有记录任何点。先跑 --record。")
    data = json.loads(POINTS.read_text(encoding="utf-8"))
    pts = data.get("points", [])
    if len(pts) < 4:
        sys.exit(f"只有 {len(pts)} 个点，至少要 4 个才能拟合（仿射有 6 个未知数，"
                 f"4 点才有 2 个自由度做残差检查）。先跑 --record 继续记录。")

    A, res = _fit(pts, True)
    max_res = float(np.max(res))
    orients = np.array([p["orient_deg"] for p in pts], float)
    spread = float(np.max(np.ptp(orients, axis=0)))
    radii = np.array([p.get("radius_px", 0.0) for p in pts], float)
    r_ratio = float(radii.max() / max(radii.min(), 1e-6)) if radii.min() > 0 else 0.0
    ys = [p["arm_mm"] for p in pts]
    outside = [p for p in ys
               if not (-100 <= p[0] <= 100 and -100 <= p[1] <= 100)]

    print(f"\n拟合并检查 {len(pts)} 个点：")
    print(f"  最大残差        : {max_res:.2f} mm      （合格线 20 mm）")
    print(f"  姿态最大差异    : {spread:.1f}°         （参考线 10°）")
    print(f"  斑块半径差异    : {r_ratio:.2f}×        （参考线 2.0×）")
    print(f"  工作区外的点    : {len(outside)} / {len(pts)}（±100 mm 之外）")
    print(f"  各点残差        : {np.round(res, 1).tolist()}")

    problems = []
    if max_res > 20.0:
        problems.append(
            f"残差 {max_res:.1f} mm 太大。最常见原因：各点**手腕姿态不同**——"
            f"夹爪沿工具轴伸出，手腕一转偏移方向就变，四个点的偏移量对不上。")
    if spread > 10.0:
        problems.append(
            f"姿态差异 {spread:.1f}°。重标时请**只动底座/大臂/小臂，别掰手腕**"
            f"（J4/J5/J6 尽量保持不动），让每次伸出夹爪的方向一致。")
    if r_ratio > 2.0:
        problems.append(
            f"检测到的斑块大小差 {r_ratio:.1f} 倍。可能某次物体被夹爪挡住、"
            f"或和别的橙色东西连成一片。请确认每次都在画面里干净地看到整个物体。")
    if outside:
        problems.append(
            f"有 {len(outside)} 个点在 ±100 mm 工作区外。这些点标出来的位置，"
            f"挥击时会被安全盒拒绝；而且说明你实际的可用范围比配置的大，需要一起调整。")

    if problems:
        print("\n✗ 不达标，拒绝写入。")
        for i, t in enumerate(problems, 1):
            print(f"  {i}) {t}")
        print("\n  重标：python tools/teach_point.py --reset 然后重新 --record")
        if not force:
            sys.exit(1)
        print("\n  （--force 已指定，仍写入，但这份标定**不该用于实际挥击**）")

    z = float(np.mean([p["arm_mm"][2] for p in pts]))
    out = {
        "affine": [[round(float(v), 6) for v in A[0]],
                   [round(float(v), 6) for v in A[1]]],
        "plane_z_mm": round(z, 2),
        "n_points": len(pts),
        "max_residual_mm": round(max_res, 2),
        "orient_spread_deg": round(spread, 2),
        "trusted": not problems,
    }
    p = ROOT / "config" / "vision_calib.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  ✓ 已写入 {p}")
    print(f"  以后相机看到物体像素 (u,v)，就换算成：")
    print(f"    x = {out['affine'][0][0]:+.4f}·u {out['affine'][0][1]:+.4f}·v "
          f"{out['affine'][0][2]:+.1f}")
    print(f"    y = {out['affine'][1][0]:+.4f}·u {out['affine'][1][1]:+.4f}·v "
          f"{out['affine'][1][2]:+.1f}    z = {out['plane_z_mm']:.1f}")
    print(f"  trusted = {out['trusted']}")


def main():
    ap = argparse.ArgumentParser(description="像素 → 机械臂坐标 标定")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--record", action="store_true", help="记录一组（末端已碰到物体）")
    g.add_argument("--auto", action="store_true",
                   help="方法二：机械臂自己走到 4 个固定点，你把物体送过去")
    g.add_argument("--show", action="store_true", help="显示已记录的点并试拟合")
    g.add_argument("--fit", action="store_true", help="拟合并写入 vision_calib.json")
    g.add_argument("--reset", action="store_true", help="清空已记录的点")
    ap.add_argument("--force", action="store_true",
                    help="质量不达标也强行写入（写入的标定不应实际使用）")
    args = ap.parse_args()

    cfg = load_yaml(ROOT / "config" / "hardware.yaml")
    cfg_vision = dict(cfg.get("camera", {}))
    cfg_vision.update(cfg.get("vision", {}) or {})
    cfg_vision.setdefault("index", 1)

    if args.record:
        return cmd_record(cfg_vision)
    if args.auto:
        return cmd_auto(cfg_vision)
    if args.show:
        cmd_show()
        return 0
    if args.fit:
        cmd_fit(force=args.force)
        return 0
    if POINTS.exists():
        POINTS.unlink()
    print("已清空标定点。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
