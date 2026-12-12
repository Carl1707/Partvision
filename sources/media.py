import cv2
import numpy as np


class Media:
    def __init__(self, kind, path):
        self.kind = kind
        self.path = path
        self.fps = 0
        if kind == "image":
            self.image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            if self.image is None:
                raise ValueError("无法解码图片")
        else:
            self.cap = cv2.VideoCapture(path)
            if not self.cap.isOpened():
                self.cap.release()
                raise ValueError("无法打开输入，请检查设备权限或文件格式")
            self.fps = self.cap.get(cv2.CAP_PROP_FPS)

    def read(self, dt, opt):
        if self.kind == "image":
            return self.image.copy(), {}
        ok, frame = self.cap.read()
        if not ok and self.kind == "video":
            self.cap.release()
            self.cap = cv2.VideoCapture(self.path)
            ok, frame = self.cap.read()
        if not ok:
            raise ValueError("读取失败，请重新选择输入")
        return frame, {}

    def close(self):
        if hasattr(self, "cap"):
            self.cap.release()
