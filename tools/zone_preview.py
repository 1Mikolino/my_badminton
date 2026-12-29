"""Live USB marker-to-zone test, in displayed pixels only. No actuator or file I/O."""
import argparse
from collections import deque
import math
import json
from pathlib import Path
import time
import os

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
import cv2
import numpy as np

TITLE = "Badminton | USB | 2D zone test"
MINT = (119, 238, 135)
AMBER = (44, 191, 255)
WHITE = (236, 232, 227)


def marker(frame, previous=None):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (96, 115, 53), (132, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    candidates = []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        area = cv2.contourArea(contour)
        if not 150 <= area <= 5200:
            continue
        (cx, cy), (w, h), _ = rect = cv2.minAreaRect(contour)
        if min(w, h) < 10 or min(w, h) / max(w, h) < .55:
            continue
        fill = area / (w*h)
        if fill < .63:
            continue
        center = round(cx), round(cy)
        score = fill - .17*abs(math.log(area/850))
        if previous is not None:
            delta = math.dist(center, previous)
            if delta > 88:
                continue
            score -= delta/150
        candidates.append((score, center, np.rint(cv2.boxPoints(rect)).astype(np.int32)))
    return max(candidates, key=lambda c: c[0])[1:] if candidates else None


class Zone:
    def __init__(self, center=(251, 253), radius=34):
        self.center, self.radius = center, radius
        self.entries = 0
        self.reset()

    def reset(self):
        self.armed = self.inside = False
        self.run = self.outside = 0

    def update(self, p):
        if p is None:
            self.reset()
            return "NO BLUE TARGET"
        d = math.dist(self.center, p)
        if d > self.radius + 6:
            self.run = 0
            self.outside += 1
            if self.outside >= 3:
                self.armed, self.inside = True, False
            return "READY" if self.armed else "WAIT"
        self.outside = 0
        if d <= self.radius:
            self.run += 1
            if self.armed and self.run >= 2:
                self.entries += 1
                self.armed, self.inside = False, True
        else:
            self.run = 0
        if self.inside:
            return "IN ZONE"
        return "APPROACH" if self.armed else "MOVE OUT FIRST"


def main(index, exclude_right=0, replay=None):
    trajectory = None
    started = None
    if replay is not None:
        plan = json.loads(replay.read_text(encoding="utf8"))
        if plan.get("mode") != "simulation_only":
            raise ValueError("Only offline replay files are supported")
        trajectory = plan["simulated_j1_deg"]
    width = 480 - exclude_right
    cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
    if not cap.isOpened():
        raise RuntimeError("USB camera unavailable")
    zone = Zone()
    trail = deque(maxlen=20)
    samples = deque(maxlen=90)
    previous = None
    missed = 0
    report = flash = 0
    cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)

    def click(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN and 0 <= x < width and 0 <= y < 640:
            zone.__init__((x, y))

    cv2.setMouseCallback(TITLE, click)
    try:
        while True:
            ok, raw = cap.read()
            if not ok or raw.shape[:2] != (480, 640):
                break
            now = time.monotonic()
            frame = cv2.rotate(raw, cv2.ROTATE_90_COUNTERCLOCKWISE)
            found = marker(frame[:, :width], previous)
            if exclude_right:
                frame[:, width:] //= 3
                cv2.line(frame, (width, 0), (width, 639), (90,90,90), 1)
            point = found[0] if found else None
            samples.append((now, point is not None))
            count = zone.entries
            state = zone.update(point)
            if count != zone.entries:
                flash = now + .65
                if trajectory and started is None:
                    started = now
                    print("SIMULATION START", flush=True)
                print("ENTRY", zone.entries, point, flush=True)
            if found:
                previous, missed = point, 0
                trail.append(point)
                cv2.polylines(frame, [np.array(trail, np.int32)], False, MINT, 2)
                cv2.polylines(frame, [found[1]], True, MINT, 2)
                cv2.circle(frame, point, 3, MINT, -1)
            else:
                missed += 1
                if missed >= 3:
                    trail.clear()
                    previous = None
            color = MINT if now < flash or zone.inside else AMBER
            cv2.circle(frame, zone.center, zone.radius, color, 2, cv2.LINE_AA)
            cv2.drawMarker(frame, zone.center, color, cv2.MARKER_CROSS, 12, 1)
            view = cv2.copyMakeBorder(frame,0,135 if trajectory else 97,0,0,cv2.BORDER_CONSTANT,value=(28,23,20))
            fps = (len(samples)-1)/max(.001, now-samples[0][0])
            detected = sum(s[1] for s in samples)
            lines = [f"{state}    Entries: {zone.entries}",
                     f"{fps:.0f} fps   Blue: {detected}/{len(samples)}   {point or '--'}",
                     "2D only    Click: set zone    R: reset    Q: exit"]
            for i, msg in enumerate(lines):
                cv2.putText(view,msg,(10,665+29*i),cv2.FONT_HERSHEY_SIMPLEX,
                            .56 if i < 2 else .49,color if i == 0 else WHITE,1,cv2.LINE_AA)
            if trajectory:
                msg = "SIM ONLY    Arm disabled    Waiting for entry"
                if started is not None:
                    i = int((now-started)*30)
                    if i >= len(trajectory):
                        started = None
                        print("SIMULATION RETURNED", flush=True)
                    else:
                        msg = f"SIM ONLY    J1 {trajectory[i]:.2f} deg    Arm disabled"
                        cv2.line(view,(10,767),(10+round(460*i/len(trajectory)),767),AMBER,3)
                cv2.putText(view,msg,(10,755),cv2.FONT_HERSHEY_SIMPLEX,.5,AMBER,1,cv2.LINE_AA)
            if now >= report:
                print(time.strftime("%H:%M:%S"), *lines[:2], flush=True)
                report = now + 1
            cv2.imshow(TITLE,view)
            key = cv2.waitKey(1) & 255
            if key in (27,81,113) or cv2.getWindowProperty(TITLE,cv2.WND_PROP_VISIBLE)<1:
                break
            if key in (82,114):
                zone = Zone(zone.center)
                trail.clear()
                previous = None
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index",type=int,required=True)
    parser.add_argument("--exclude-right",type=int,default=0,help="Ignore display on right (pixels)")
    parser.add_argument("--replay",type=Path,help="Offline zone_replay JSON for display only")
    args = parser.parse_args()
    if not 0 <= args.exclude_right < 190:
        parser.error("Invalid right margin")
    main(args.index, args.exclude_right, args.replay)

