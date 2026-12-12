"""Physical camera adapter. Owned by the capture thread."""

import cv2
import numpy as np


class USBCamera:
    def __init__(self, index: int, cfg: dict):
        self.cap = cv2.VideoCapture(index)
        try:
            if not self.cap.isOpened():
                raise RuntimeError(
                    f"无法打开摄像头 {index}，请检查设备编号、权限和占用情况"
                )
            # Some devices negotiate a different mode. Always use frame.shape.
            for prop, key in [
                (cv2.CAP_PROP_FRAME_WIDTH, "width"),
                (cv2.CAP_PROP_FRAME_HEIGHT, "height"),
                (cv2.CAP_PROP_FPS, "fps"),
            ]:
                self.cap.set(prop, cfg[key])
        except Exception:
            self.close()
            raise

    def read(self, dt: float, opt: dict) -> tuple[np.ndarray, dict]:
        ok, image = self.cap.read()
        if not ok or image is None or not image.size:
            raise RuntimeError("摄像头未返回画面，请检查连接并重新选择设备")
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("摄像头需要输出 8 位 BGR、BGRA 或灰度图像")
        return np.ascontiguousarray(image), {}

    def close(self):
        self.cap.release()
