"""Evaluate a full pass for each selected seed, layout and capture mode."""

import argparse
import csv
import sys
import time
from collections import defaultdict

import numpy as np

from partvision.settings import DEFAULT, ROOT
from partvision.simulation.scene_builder import LIGHTS, SURFACES
from partvision.simulation.table import LEVELS, zone
from partvision.simulation.trajectory import DIST
from partvision.sources.simulation_camera import SimulationCamera
from vision.detector import NAMES, Detector

from .metrics import score, summary


def evaluate(seed=42, level=1, frames=96, stress=True):
    cfg = dict(DEFAULT, seed=seed, complexity=level)
    camera = SimulationCamera(cfg)
    detector = Detector()
    groups = defaultdict(list)
    elapsed = []
    try:
        for mode in [0, 3] if stress else [0]:
            cfg["mode"] = mode
            camera.motion.distance = 0
            step = DIST[-1] / (frames - 1) / cfg["speed"] / (2 if mode == 3 else 1)
            name = "巡航" if mode == 0 else "压力"
            for i in range(frames):
                image, info = camera.read(step if i else 0, cfg)
                start = time.perf_counter()
                boxes = detector.process(image).boxes
                elapsed.append((time.perf_counter() - start) * 1000)
                truth, ignored = info["truth"], info["ignored"]
                row = score(truth, boxes, ignored)
                col, r = zone(*info["xy"])
                for label in (
                    "合计",
                    SURFACES[col],
                    LIGHTS[r],
                    "ABC"[r] + str(col + 1),
                ):
                    groups[name, label].append(row)
                for k, label in enumerate(NAMES):
                    groups[name, label].append(
                        score(
                            [a for a in truth if a.kind == k],
                            [a for a in boxes if a.kind == k],
                            [a for a in ignored if a.kind == k],
                        )
                    )
    finally:
        camera.close()
    folder = ROOT / "results"
    folder.mkdir(exist_ok=True)
    path = folder / f"仿真评价_{seed}_L{level}.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "复杂度",
                "模式",
                "分组",
                "帧数",
                "正确",
                "误检",
                "漏检",
                "精确率",
                "召回率",
                "F1",
                "每帧每类平均数量误差",
            ]
        )
        for (mode, label), rows in groups.items():
            counts = np.sum(rows, axis=0)[:3].astype(int)
            precision, recall, f1, error = summary(rows)
            record = [
                LEVELS[level],
                mode,
                label,
                len(rows),
                *counts,
                precision,
                recall,
                f1,
                error if label not in NAMES else "",
            ]
            writer.writerow(record)
            if label == "合计":
                print(seed, *record, flush=True)
    print(path, "识别耗时中位数 (ms)", round(np.median(elapsed), 1), flush=True)


if __name__ == "__main__":
    # Redirected Windows consoles can default to an ANSI code page that
    # cannot encode the Chinese group labels and output paths.
    if sys.platform == "win32" and sys.stdout is not None:
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("seeds", nargs="*", type=int, default=[42])
    parser.add_argument(
        "--levels", nargs="+", type=int, choices=range(3), default=range(3)
    )
    parser.add_argument("--normal-only", action="store_true")
    args = parser.parse_args()
    for seed in args.seeds:
        for level in args.levels:
            evaluate(seed, level, stress=not args.normal_only)
