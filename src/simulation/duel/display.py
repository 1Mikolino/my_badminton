"""Optional replay displays. Neither is connected to the control loop."""
from collections import deque
from contextlib import contextmanager
from pathlib import Path
import shutil
import subprocess
import time

import mujoco as mj
import numpy as np

from .scene import camera


def trail(scene, positions):
    for i, position in enumerate(reversed(positions)):
        if scene.ngeom >= scene.maxgeom:
            break
        size = .006*(1-i/len(positions))
        mj.mjv_initGeom(scene.geoms[scene.ngeom], mj.mjtGeom.mjGEOM_SPHERE,
                        np.full(3, size), position, np.eye(3).ravel(),
                        np.array([1, .84, .26, .78], dtype=np.float32))
        scene.ngeom += 1


def labels(match):
    score = match.score
    last = match.result
    status = "PLAY"
    if last:
        status = last["reason"].upper()
        if last["winner"]:
            status += "   +1 " + last["winner"].upper()
    return (f'LEFT   {score["left"]}   -   {score["right"]}   RIGHT',
            f'RALLY {match.round:02d}     {len(match.contacts):02d} HITS     {match.data.time:05.2f} s',
            status)


@contextmanager
def live(match, speed):
    from mujoco import viewer
    paused = False

    def key(code):
        nonlocal paused
        if code == 32:
            paused = not paused

    # Keep GUI perturbations and resets out of the simulated plant.
    display = mj.MjData(match.model)
    with viewer.launch_passive(match.model, display, key_callback=key,
                               show_left_ui=False, show_right_ui=False) as handle:
        cam = camera()
        handle.cam.lookat[:] = cam.lookat
        handle.cam.distance = cam.distance
        handle.cam.azimuth = cam.azimuth
        handle.cam.elevation = cam.elevation
        positions = deque(maxlen=12)
        start = time.monotonic()

        def frame():
            nonlocal start
            if not handle.is_running():
                return False
            if match.ticks == 0:
                positions.clear()
                start = time.monotonic()
            positions.append(match.data.qpos[12:15].copy())
            display.qpos[:] = match.data.qpos
            display.time = match.data.time
            mj.mj_forward(match.model, display)
            with handle.lock():
                scene = handle.user_scn
                scene.ngeom = 0
                trail(scene, positions)
            score, detail, status = labels(match)
            handle.set_texts((mj.mjtFont.mjFONT_NORMAL, None, f"{score}\n{detail}\n{status}", ""))
            handle.sync()
            time.sleep(max(0, start+match.data.time/speed-time.monotonic()))
            if match.result:
                time.sleep(.65)
            while paused and handle.is_running():
                begin = time.monotonic()
                handle.sync()
                time.sleep(.02)
                start += time.monotonic()-begin
            return handle.is_running()
        yield frame


@contextmanager
def movie(match, path, speed, fps=30):
    from PIL import Image, ImageDraw, ImageFont
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("MP4 export requires ffmpeg on PATH")
    width, height = 1280, 720
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    args = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", "-crf", "17", "-movflags", "+faststart", str(path)]

    def font(name, size):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            return ImageFont.load_default(size=size)

    title = font("segoeuib.ttf", 29)
    small = font("consolab.ttf", 21)
    cam = camera()
    positions = deque(maxlen=10)
    with mj.Renderer(match.model, height, width) as renderer, subprocess.Popen(
            args, stdin=subprocess.PIPE) as process:
        def frame():
            if match.ticks == 0:
                positions.clear()
            positions.append(match.data.qpos[12:15].copy())
            renderer.update_scene(match.data, camera=cam)
            trail(renderer.scene, positions)
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image)
            score, detail, status = labels(match)
            draw.text((44, 28), "myCobot 280 M5", font=title, fill="#f7fafc")
            draw.text((45, 74), "MUJOCO   /   TABLETOP", font=small, fill="#95afbf")
            draw.text((640, 52), score, font=title, anchor="mm", fill="#ffffff")
            draw.rounded_rectangle((451, 40, 459, 68), 4, "#19b7fc")
            draw.rounded_rectangle((821, 40, 829, 68), 4, "#ff6028")
            draw.text((1235, 42), detail, anchor="ra", font=small, fill="#c6deea")
            draw.text((44, 657), status, font=title, fill="#ffe483")
            draw.text((1235, 667), f"{speed:.2f}x    /    SIMULATION", anchor="ra",
                      font=small, fill="#c6deea")
            rgb = image.tobytes()
            for _ in range(round(fps*.75) if match.result else 1):
                process.stdin.write(rgb)
            return True
        yield frame
    if process.returncode:
        raise RuntimeError(f"ffmpeg exited with code {process.returncode}")
