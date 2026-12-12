import time

import cv2
import numpy as np

from image_io import write_image
from settings import DEFAULT, ROOT
from sources.simulation_camera import SimulationCamera


def run():
    cv2.setNumThreads(4)
    (ROOT / "results").mkdir(exist_ok=True)
    cam = SimulationCamera(DEFAULT)
    try:
        print(cam.device, flush=True)
        times = []
        for i in range(630):
            t = time.perf_counter()
            im, _meta = cam.read(0.12, DEFAULT)
            if i >= 30:
                times.append((time.perf_counter() - t) * 1000)
            if i in (0, 40, 80, 115, 180, 300):
                write_image(ROOT / "results" / f"test{i}.jpg", im)
        print(
            "ms mean/p50/p95/p99",
            np.mean(times),
            np.percentile(times, [50, 95, 99]),
            "over budget",
            sum(np.array(times) > 1000 / DEFAULT["fps"]),
        )
    finally:
        cam.close()


if __name__ == "__main__":
    run()
