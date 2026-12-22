"""从文件、设备或仿真读取像素，按设定帧率抽取。"""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import cv2

from partvision.settings import DEFAULT, ROOT
from partvision.sources.media import Media

from . import demo

# Switching levels may start a new worker before GLFW has released the previous
# hidden window. Serialize simulation sessions without blocking the Tk thread.
_simulation_lock = Lock()


def read_image(path):
    return Media("image", str(path)).read(0, {})[0]


def video_frames(source, rate, stop):
    """视频按文件帧率抽取，摄像头按采集时钟抽取，均从第一帧开始。"""
    camera = isinstance(source, int)
    cap = cv2.VideoCapture(source)
    try:
        if not cap.isOpened():
            raise OSError(
                "无法打开摄像头，请检查编号、权限及占用情况。"
                if camera
                else "无法打开视频，请检查路径或编码。"
            )
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not 0 < fps <= 1000:
            fps = 30
        index = 0
        due = 0.0
        while not stop.is_set():
            if not cap.grab():
                if camera or index == 0:
                    raise OSError("读取画面失败，设备可能断开或文件损坏。")
                return
            clock = time.monotonic() if camera else index / fps
            index += 1
            if clock + 1e-6 < due:
                continue
            ok, bgr = cap.retrieve()
            if not ok or bgr is None:
                raise OSError("帧解码失败。")
            start = time.monotonic()
            yield bgr
            if camera:
                # 沿采集时间线取样，避免相机周期的轻微抖动导致帧率减半。
                period = 1 / rate()
                due = (clock if clock - due >= period else due) + period
            else:
                # 源时间戳决定取哪一帧，显示周期单独计时，避免非整数抽帧时快放。
                period = 1 / min(fps, rate())
                due += period
                stop.wait(max(0, period - (time.monotonic() - start)))
    finally:
        cap.release()


def open_simulation(directory, cfg):
    if Path(directory).resolve() in (ROOT, ROOT.parent):
        from partvision.sources.simulation_camera import SimulationCamera

        return SimulationCamera(cfg)
    from .external import ExternalCamera

    return ExternalCamera(directory)


def simulation_frames(directory, rate, stop):
    if not directory:
        yield from demo_frames(rate, stop)
        return

    with_pose = isinstance(directory, tuple)
    level = DEFAULT["complexity"]
    if with_pose:
        directory, level = directory
    # 仅覆盖当前窗口的分辨率，不修改 Qt 工作台或离线评价的默认配置。
    cfg = dict(DEFAULT, complexity=level, include_truth=False, width=1920, height=1080)
    # OpenGL 上下文的创建、渲染与关闭必须在同一个线程。只预取下一帧。
    with _simulation_lock, ThreadPoolExecutor(max_workers=1) as pool:
        if stop.is_set():
            return
        camera = pool.submit(open_simulation, directory, cfg).result()
        try:
            pending = pool.submit(camera.read, 0.0, cfg)
            while not stop.is_set():
                bgr, meta = pending.result()
                if stop.is_set():
                    break
                start = time.monotonic()
                dt = 1 / rate()
                pending = pool.submit(camera.read, dt, cfg)
                yield (bgr, meta) if with_pose else bgr
                stop.wait(max(0, dt - (time.monotonic() - start)))
        finally:
            pool.submit(camera.close).result()


def demo_frames(rate, stop):
    t = 0.0
    while not stop.is_set():
        start = time.monotonic()
        yield demo.frame(t)
        dt = 1 / rate()
        t += dt
        stop.wait(max(0, dt - (time.monotonic() - start)))
