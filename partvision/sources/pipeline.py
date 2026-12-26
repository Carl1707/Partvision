import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from queue import Empty, Full, Queue

import numpy as np

from partvision.evaluation.metrics import score
from partvision.sources.media import Media
from vision.detector import Detector, Result, Settings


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
    split: bool = Settings.split


class Pipeline:
    """Bounded mailboxes never mix predictions and images from different frames."""

    def __init__(self, kind, path, opt):
        self.kind, self.path = kind, path
        self.opt = opt.copy()
        self.raw = Queue(1)
        self.ready = Queue(2)
        self.recheck = deque(maxlen=1)
        self.done = threading.Event()
        self.paused = False
        self.error = ""
        self.source = None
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

    def set_split(self, enabled, frame):
        self.opt["split"] = enabled
        if frame is not None and (self.paused or self.kind == "image"):
            # Reuse the displayed pixels without modifying the frame Qt is drawing.
            self.recheck.append(replace(frame, result=None, metrics=None, detect_ms=0))

    def capture(self):
        src = None
        try:
            if self.kind == "sim":
                from partvision.sources.simulation_camera import SimulationCamera

                src = SimulationCamera(self.opt)
            elif self.kind == "camera":
                from partvision.sources.phone_camera import PhoneCamera

                src = PhoneCamera(self.path, self.opt)
            else:
                src = Media(self.kind, self.path)
            self.source = src
            fps = self.opt["fps"]
            if self.kind == "video" and src.fps > 0:
                fps = src.fps
            prev = deadline = time.perf_counter()
            idx = 0
            while not self.done.is_set():
                if self.recheck:
                    self.publish(self.raw, self.recheck.pop(), 0)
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
            self.source = None
            if src:
                src.close()

    def process(self):
        try:
            split = self.opt.get("split", Settings.split)
            det = Detector(Settings(split=split))
            while not self.done.is_set():
                try:
                    frame = self.raw.get(timeout=0.1)
                except Empty:
                    continue
                frame.split = self.opt.get("split", Settings.split)
                if frame.split != split:
                    split = frame.split
                    det = Detector(Settings(split=split))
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

    def tap(self, fx: float, fy: float) -> bool:
        """Send a normalized tap to the phone viewfinder (screen mode focus)."""
        src = self.source
        if src is None or not hasattr(src, "tap"):
            return False
        try:
            return bool(src.tap(fx, fy))
        except Exception:  # noqa: BLE001 - focus tap must not stop the stream
            return False

    def close(self):
        self.done.set()
        for t in self.threads:
            t.join(timeout=2)
