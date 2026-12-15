"""使用当前仓库的仿真和识别器逐帧评测。运行 python -m partvision.evaluation.evaluate [seed]。"""

import csv
import sys
import time

import numpy as np

from partvision.settings import DEFAULT, ROOT
from partvision.sources.simulation_camera import SimulationCamera
from vision.detector import NAMES, Detector

from .metrics import score, summary


def evaluate(seed=42):
    cfg = dict(DEFAULT, seed=seed)
    camera = SimulationCamera(cfg)
    print(camera.device)
    detector = Detector()
    rows = []
    by_class = [[], [], []]
    elapsed = []
    try:
        # 固定时间步，沿自动路径经过四种桌面、三段光照。
        for i in range(72):
            image, info = camera.read(0 if i == 0 else 0.6, cfg)
            start = time.perf_counter()
            boxes = detector.process(image).boxes
            elapsed.append((time.perf_counter() - start) * 1000)
            truth = info["truth"]
            rows.append(score(truth, boxes))
            for k in range(3):
                by_class[k].append(
                    score(
                        [a for a in truth if a.kind == k],
                        [a for a in boxes if a.kind == k],
                    )
                )
    finally:
        camera.close()
    print("识别耗时中位数 (ms)", round(np.median(elapsed), 1))
    folder = ROOT / "results"
    folder.mkdir(exist_ok=True)
    with (folder / f"仿真评价_{seed}.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "类别",
                "正确",
                "误检",
                "漏检",
                "精确率",
                "召回率",
                "F1",
                "每帧每类平均数量误差",
            ]
        )
        for label, group in zip([*NAMES, "合计"], [*by_class, rows]):
            counts = np.sum(group, axis=0)[:3].astype(int)
            precision, recall, f1, error = summary(group)
            row = [
                label,
                *counts,
                precision,
                recall,
                f1,
                error if group is rows else "",
            ]
            print(*row)
            writer.writerow(row)


if __name__ == "__main__":
    evaluate(int(sys.argv[1]) if len(sys.argv) > 1 else 42)
