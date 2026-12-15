"""Use Python's filesystem encoding for Unicode paths on every platform."""

from pathlib import Path

import cv2
import numpy as np


def write_image(path: str | Path, image: np.ndarray) -> None:
    path = Path(path)
    ok, data = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError("图像编码失败")
    path.write_bytes(data.tobytes())
