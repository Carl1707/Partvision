import argparse
import sys
from pathlib import Path

import cv2
from PySide6.QtWidgets import QApplication

# 同时支持从仓库根目录运行模块和直接执行本脚本。
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from partvision.gui.runtime import prepare
from partvision.gui.window import Window

if __name__ == "__main__":
    prepare()
    cv2.setNumThreads(4)
    app = QApplication(sys.argv)
    parser = argparse.ArgumentParser(description="PartVision")
    parser.add_argument(
        "--camera", type=int, metavar="INDEX", help="直接打开指定真实摄像头"
    )
    args = parser.parse_args(app.arguments()[1:])
    window = Window(args.camera)
    window.show()
    sys.exit(app.exec())
