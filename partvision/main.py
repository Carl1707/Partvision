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
        "--camera",
        nargs="?",
        type=int,
        const=-1,
        default=None,
        metavar="INDEX",
        help="直接打开手机摄像头（可选 scrcpy 相机编号，默认读取配置）",
    )
    parser.add_argument(
        "--phone", action="store_true", help="同 --camera（手机摄像头）"
    )
    parser.add_argument(
        "--phone-screen",
        action="store_true",
        help="手机摄像头使用相机 App 镜像模式（点击画面对焦）",
    )
    args = parser.parse_args(app.arguments()[1:])
    overrides = {}
    if args.phone_screen:
        overrides["phone_mode"] = "screen"
    if args.camera is not None and args.camera >= 0:
        overrides["phone_camera_id"] = args.camera
    open_camera = args.phone or args.phone_screen or args.camera is not None
    window = Window(
        None,
        "camera" if open_camera else None,
        overrides or None,
    )
    window.show()
    sys.exit(app.exec())
