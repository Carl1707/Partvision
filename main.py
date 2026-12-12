import argparse
import sys

import cv2
from PySide6.QtWidgets import QApplication

from gui.runtime import prepare
from gui.window import Window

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
