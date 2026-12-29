"""USB side camera, local pixel tracking only. Drag a tight box around the target."""
import argparse
import os
import time
from collections import deque

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
import cv2
import numpy as np

TITLE = "Badminton | USB | 2D tracking"
GREEN = (111, 235, 155)
GOLD = (72, 199, 255)


class Tracker:
    def __init__(self):
        self.patch = self.center = None
        self.misses = 0
        self.history = deque(maxlen=35)

    def select(self, frame, box):
        x, y, w, h = box
        patch = frame[y:y+h, x:x+w]
        if min(w, h) < 8 or max(w, h) > 180 or patch.std() < 9:
            return False
        self.patch = patch.copy()
        self.center = (x+w//2, y+h//2)
        self.history.clear()
        self.misses = 0
        return True

    def locate(self, frame):
        h, w = self.patch.shape
        x, y = self.center
        r = 100 if self.misses < 3 else max(frame.shape)
        x0, y0 = max(0, x-r-w), max(0, y-r-h)
        area = frame[y0:y+r+h, x0:x+r+w]
        scores = cv2.matchTemplate(area, self.patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, (u, v) = cv2.minMaxLoc(scores)
        if score < (.70 if self.misses < 3 else .82):
            self.misses += 1
            if self.misses > 2:
                self.history.clear()
            return None
        self.misses = 0
        x, y = u+x0, v+y0
        self.center = (x+w//2, y+h//2)
        self.history.append(self.center)
        return x, y, w, h, score


def main(index):
    cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
    if not cap.isOpened():
        raise RuntimeError("USB camera unavailable")
    tracker = Tracker()
    start = frozen = end = gray = None
    status = "Drag a box around the shuttle"
    times = deque(maxlen=30)
    report_at = 0

    def draw_box(event, x, y, flags, userdata):
        nonlocal start, end, frozen, status
        if gray is None:
            return
        x, y = max(0, min(gray.shape[1]-1, x)), max(0, min(gray.shape[0]-1, y))
        if event == cv2.EVENT_LBUTTONDOWN:
            start = end = (x, y)
            frozen = gray.copy()
        elif start is not None:
            end = (x, y)
            if event == cv2.EVENT_LBUTTONUP:
                a, b = start
                if abs(a-x)+abs(b-y) < 5:
                    a, b, x, y = max(0,x-16), max(0,y-16), min(x+16,gray.shape[1]), min(y+16,gray.shape[0])
                box = (min(a,x), min(b,y), abs(a-x), abs(b-y))
                status = "Select a clear edge" if not tracker.select(frozen, box) else "Tracking"
                start = end = frozen = None

    cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(TITLE, draw_box)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.monotonic()
            times.append(now)
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            color = GOLD
            if start is not None:
                frame = cv2.cvtColor(frozen, cv2.COLOR_GRAY2BGR)
                cv2.rectangle(frame, start, end, GOLD, 2)
                status = "Release to track"
            elif tracker.patch is not None:
                result = tracker.locate(gray)
                status = "Lost - select again"
                if result is not None:
                    x,y,w,h,score = result
                    color = GREEN
                    cv2.rectangle(frame,(x,y),(x+w,y+h),GREEN,2)
                    cv2.polylines(frame,[np.array(tracker.history,np.int32)],False,GOLD,2)
                    cv2.circle(frame,tracker.center,3,GREEN,-1)
                    status = f"Pixel {tracker.center}   match {score:.2f}"
            fps = (len(times)-1)/max(.001, times[-1]-times[0])
            view = cv2.copyMakeBorder(frame,0,68,0,0,cv2.BORDER_CONSTANT,value=(28,23,20))
            for i, (msg, ink) in enumerate([(status,color),(f"USB  {fps:.0f} fps    R reset    Q exit    2D only",(219,218,211))]):
                cv2.putText(view,msg,(10,len(frame)+25+29*i),cv2.FONT_HERSHEY_SIMPLEX,.55,ink,1,cv2.LINE_AA)
            if now >= report_at:
                print(frame.shape, round(fps,1), status, flush=True)
                report_at = now+5
            cv2.imshow(TITLE,view)
            key = cv2.waitKey(1) & 255
            if key in (27,ord("q"),ord("Q")) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE)<1:
                break
            if key in (ord("r"),ord("R")):
                tracker = Tracker()
                status = "Drag a box around the shuttle"
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", type=int, required=True)
    main(ap.parse_args().index)

