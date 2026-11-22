# -*- coding: utf-8 -*-
"""摄像头实时预览：调朝向 / 确认画面 / 保存快照。

用法：
    python tools/cam_preview.py                 # 默认索引 1（USB 相机）
    python tools/cam_preview.py --index 0       # 笔记本自带摄像头
    python tools/cam_preview.py --save shot.png # 按 s 键存图 / --save 直接存一张就退

窗口里的东西：
    · 中心准星 + 三等分网格     —— 辅助把工作区放中间
    · 亮度、帧率、分辨率
    · 绿色物体会被圈出来         —— 用 HSV 阈值粗筛，摆球时看球会不会被认出来

按键：q 退出，s 存图，+/- 调曝光目标亮度参考值不适用（自动曝光），空格暂停。

⚠ 注意：USB 相机自动曝光需要约 1~2 秒才稳定，前 20~40 帧是黑的。
   本工具会先丢弃这么多帧再显示/存图，避免存到黑图。
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "simulation"))
sys.path.insert(0, str(ROOT / "src"))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import cv2
import numpy as np


def open_cam(index, warmup=30):
    """打开摄像头并丢预热帧（自动曝光需要时间）。"""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
    if not cap.isOpened():
        return None
    for _ in range(warmup):
        cap.read()
        time.sleep(0.02)
    return cap


def draw_overlay(frame):
    h, w = frame.shape[:2]
    out = frame.copy()
    for k in (1, 2):
        cv2.line(out, (w * k // 3, 0), (w * k // 3, h), (0, 255, 255), 1)
        cv2.line(out, (0, h * k // 3), (w, h * k // 3), (0, 255, 255), 1)
    cx, cy = w // 2, h // 2
    cv2.line(out, (cx - 20, cy), (cx + 20, cy), (0, 255, 255), 2)
    cv2.line(out, (cx, cy - 20), (cx, cy + 20), (0, 255, 255), 2)
    return out


def find_green(frame):
    """粗筛亮色/绿色物体，用来确认"球能不能被认出来"。"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([35, 80, 80]), np.array([85, 255, 255]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        if cv2.contourArea(c) < 200:
            continue
        (x, y), r = cv2.minEnclosingCircle(c)
        out.append((int(x), int(y), int(r)))
    return out


def main():
    ap = argparse.ArgumentParser(description="摄像头实时预览")
    ap.add_argument("--index", type=int, default=1, help="摄像头索引（默认 1 = USB 相机）")
    ap.add_argument("--save", type=str, default=None,
                    help="存一张图就退出（不给则开窗口交互）")
    ap.add_argument("--warmup", type=int, default=30, help="预热丢弃帧数（默认 30）")
    args = ap.parse_args()

    cap = open_cam(args.index, args.warmup)
    if cap is None:
        sys.exit(f"打不开摄像头索引 {args.index}。用 --index 0/1/2 试别的。")

    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        sys.exit("打不开或读不到帧。")
    print(f"索引 {args.index}: {frame.shape[1]}x{frame.shape[0]}，"
          f"平均亮度 {frame.mean():.1f}")

    if args.save:
        cv2.imwrite(args.save, frame)
        print(f"已保存 {args.save}")
        cap.release()
        return 0

    paused = False
    print("窗口已开：q 退出 / s 存图 / 空格按暂停")
    last = time.time()
    fps = 0.0
    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
            last = now
        view = draw_overlay(frame)
        for (x, y, r) in find_green(frame):
            cv2.circle(view, (x, y), r, (0, 0, 255), 2)
            cv2.circle(view, (x, y), 2, (0, 0, 255), -1)
        cv2.putText(view, f"idx {args.index}  {frame.shape[1]}x{frame.shape[0]}  "
                         f"{fps:5.1f} fps  mean {frame.mean():5.1f}",
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.imshow("camera preview (q=quit, s=save, space=pause)", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            p = ROOT / "cam_shot.png"
            cv2.imwrite(str(p), frame)
            print(f"已保存 {p}")
        if key == ord(" "):
            paused = not paused

    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
