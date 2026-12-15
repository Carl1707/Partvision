"""从仓库根目录运行 python -m recognition_gui。"""

import sys
import tkinter as tk

import cv2

from .app import App


def enable_dpi():
    """在创建 Tk 窗口前启用原生像素绘制，避免 Windows 将整窗拉伸。"""
    if sys.platform == "win32":
        import ctypes

        user32 = ctypes.windll.user32
        if hasattr(user32, "SetProcessDpiAwarenessContext"):
            if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
                return
        user32.SetProcessDPIAware()


if __name__ == "__main__":
    enable_dpi()
    cv2.setNumThreads(min(4, cv2.getNumThreads()))
    window = tk.Tk()
    App(window)
    window.mainloop()
