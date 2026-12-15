"""Measure Qt paint calls separately from frames submitted by the GUI timer."""

import sys
from pathlib import Path
import time

import cv2
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

# 同时支持从仓库根目录运行模块和直接执行本脚本。
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from partvision.gui.runtime import prepare
from partvision.gui.window import Window


def run():
    prepare()
    cv2.setNumThreads(4)
    app = QApplication(sys.argv)
    w = Window()
    w.show()
    w.overlay.click()

    def sample():
        return np.array(
            [time.perf_counter(), len(w.history), w.view.paints, *w.pipe.drops]
        )

    def begin():
        if not w.frame:
            raise RuntimeError("No frames")
        start = sample()

        def stop():
            dt, n, paint, skip, drop = sample() - start
            print(
                f"{dt:.2f}s  submit {n / dt:.2f} FPS  paint {paint / dt:.2f} FPS  dropped {skip:g}/{drop:g}"
            )
            print(
                "read/submit latency ms p50,p95,p99",
                np.percentile(
                    [[r[2], r[4]] for r in list(w.history)[-int(n) :]],
                    [50, 95, 99],
                    axis=0,
                ),
            )
            w.close()

        QTimer.singleShot(12000, stop)

    QTimer.singleShot(2500, begin)
    QTimer.singleShot(20000, app.quit)
    app.exec()


if __name__ == "__main__":
    run()
