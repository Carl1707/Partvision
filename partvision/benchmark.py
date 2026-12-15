import sys
from pathlib import Path
import time

import cv2
import numpy as np

# 同时支持从仓库根目录运行模块和直接执行本脚本。
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from partvision.image_io import write_image
from partvision.settings import DEFAULT, ROOT
from partvision.sources.simulation_camera import SimulationCamera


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
