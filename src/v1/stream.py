"""Latest-frame acquisition, timestamped recordings and deterministic replay."""
import csv
from collections import deque
from pathlib import Path
import threading
import time
import subprocess
import re
import cv2
import numpy as np


def camera_index(name):
    """Resolve the friendly name in DirectShow's video enumeration, not PnP order."""
    result = subprocess.run(["ffmpeg","-hide_banner","-list_devices","true","-f","dshow","-i","dummy"],
                            capture_output=True,timeout=8,encoding="utf8",errors="replace")
    names = re.findall(r'\[dshow @ [^\]]+\] "(.+?)" \(video\)',result.stderr)
    if names.count(name)!=1:
        raise RuntimeError(f"无法唯一定位 {name}，已发现 {names}。请检查相机连接。")
    return names.index(name)


class Camera:
    def __init__(self, cfg, fps, exposure):
        self.cap = None
        apis = (cv2.CAP_DSHOW,) if cfg.get("dshow_only") else (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY)
        for api in apis:
            cap = cv2.VideoCapture(cfg["index"], api)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,cfg["width"])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT,cfg["height"])
            cap.set(cv2.CAP_PROP_FPS,fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
            if exposure is not None:
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE,.25)
                if not cap.set(cv2.CAP_PROP_EXPOSURE,exposure):
                    print("Exposure request unsupported")
            if cap.read()[0]:
                self.cap = cap
                break
            cap.release()
        if not self.cap:
            raise RuntimeError("Camera unavailable, check --index")
        print("Camera",cap.getBackendName(), "reported FPS",cap.get(cv2.CAP_PROP_FPS))
        self.done = False
        self.newest = None
        self.history = deque(maxlen=180)
        self.worker = threading.Thread(target=self.read,daemon=True)
        self.worker.start()
        self.warmup = cfg["warmup_frames"]

    def read(self):
        while not self.done:
            ok, frame = self.cap.read()
            if not ok:
                self.done = True
                break
            self.newest = time.perf_counter(),frame
            self.history.append(self.newest)

    def __iter__(self):
        last = None
        while True:
            start = time.perf_counter()
            while self.newest is last:
                if self.done or time.perf_counter()-start>1:
                    raise RuntimeError("Camera stalled")
                time.sleep(.001)
            last = self.newest
            if self.warmup > 0:
                self.warmup -= 1
            else:
                yield last

    def close(self):
        self.done = True
        self.worker.join(1)
        if not self.worker.is_alive():
            self.cap.release()


def replay(path):
    cap = cv2.VideoCapture(str(path))
    stamps = Path(str(path)+".csv")
    try:
        if not cap.isOpened():
            raise ValueError("Cannot open video")
        times = None
        if stamps.exists():
            with stamps.open() as f:
                times = [float(row["t"]) for row in csv.DictReader(f)]
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield (times[i] if times is not None else i/(cap.get(cv2.CAP_PROP_FPS) or 30)),frame
            i += 1
        if not i or (times is not None and len(times)!=i):
            raise ValueError("Empty or mismatched video/log")
    finally:
        cap.release()


def demo():
    for i in range(60):
        frame = np.full((480,640,3),37,np.uint8)
        if 10 <= i < 25:
            x,y = 300+i-10, 20+30*(i-10)
            cv2.fillConvexPoly(frame,np.int32([[x-10,y-12],[x+10,y-12],[x+4,y+6],[x-4,y+6]]),(247,247,247))
            cv2.circle(frame,(x,y+7),5,(220,220,220),-1)
            frame = cv2.blur(frame,(1,11))
        yield i/30,frame

