import threading
import time
from dataclasses import dataclass
from queue import Empty, Full, Queue

import numpy as np

from partvision.evaluation.metrics import score
from partvision.sources.media import Media
from partvision.sources.usb_camera import USBCamera
from vision.detector import Detector, Result


@dataclass
class Frame:
    id: int
    start: float
    image: np.ndarray
    meta: dict
    read_ms: float
    result: Result | None = None
    detect_ms: float = 0.0
    metrics: tuple | None = None


class Pipeline:
    """Bounded mailboxes never mix predictions and images from different frames."""

    def __init__(self, kind, path, opt):
        self.kind, self.path = kind, path
        self.opt = opt.copy()
        self.raw = Queue(1)
        self.ready = Queue(2)
        self.done = threading.Event()
        self.paused = False
        self.error = ""
        self.drops = [0, 0]
        self.threads = [
            threading.Thread(target=f, daemon=True)
            for f in (self.capture, self.process)
        ]
        for t in self.threads:
            t.start()

    def publish(self, q, item, i):
        try:
            q.put_nowait(item)
        except Full:
            try:
                q.get_nowait()
                self.drops[i] += 1
            except Empty:
                pass
            q.put_nowait(item)

    def capture(self):
        src = None
        try:
            if self.kind == "sim":
                from partvision.sources.simulation_camera import SimulationCamera

                src = SimulationCamera(self.opt)
            elif self.kind == "camera":
                src = USBCamera(self.path, self.opt)
            else:
                src = Media(self.kind, self.path)
            fps = self.opt["fps"]
            if self.kind == "video" and src.fps > 0:
                fps = src.fps
            prev = deadline = time.perf_counter()
            idx = 0
            while not self.done.is_set():
                if idx and (self.paused or self.kind == "image"):
                    self.done.wait(0.01)
                    prev = deadline = time.perf_counter()
                    continue
                now = time.perf_counter()
                if now < deadline:
                    self.done.wait(deadline - now)
                    continue
                opt = self.opt.copy()
                image, meta = src.read(min(now - prev, 0.1), opt)
                idx += 1
                self.publish(
                    self.raw,
                    Frame(idx, now, image, meta, (time.perf_counter() - now) * 1000),
                    0,
                )
                prev = now
                deadline = max(deadline + 1 / fps, now)
        except Exception as e:  # noqa: BLE001 - report worker failures to the GUI
            self.error = f"{type(e).__name__} {e}"
            self.done.set()
        finally:
            if src:
                src.close()

    def process(self):
        try:
            det = Detector()
            while not self.done.is_set():
                try:
                    frame = self.raw.get(timeout=0.1)
                except Empty:
                    continue
                t = time.perf_counter()
                frame.result = det.process(frame.image)
                if frame.result is not None:
                    frame.detect_ms = (time.perf_counter() - t) * 1000
                    if "truth" in frame.meta:
                        frame.metrics = score(
                            frame.meta["truth"],
                            frame.result.boxes,
                            frame.meta.get("ignored", ()),
                        )
                self.publish(self.ready, frame, 1)
        except Exception as e:  # noqa: BLE001 - report worker failures to the GUI
            self.error = f"{type(e).__name__} {e}"
            self.done.set()

    def close(self):
        self.done.set()
        for t in self.threads:
            t.join(timeout=2)
