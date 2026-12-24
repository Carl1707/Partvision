"""工作台和离线评测的识别入口。输入为原始 BGR 图像，输出框使用原图坐标。"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from .processing import classify, correct_light, outlines, segment, split_contact

NAMES = ("硬币", "螺母", "螺钉")


@dataclass(frozen=True)
class Box:
    kind: int  # 0 coin, 1 nut, 2 screw
    xywh: tuple[int, int, int, int]


@dataclass
class Result:
    boxes: list[Box]
    stages: dict[str, np.ndarray] = field(default_factory=dict)  # uint8 gray or BGR


@dataclass(frozen=True)
class Settings:
    exposure: str = "自动"
    sensitivity: int = 100  # 边缘灵敏度，百分比
    min_area: int = 260  # 以 1280 × 720 为基准
    screw_ratio: float = 1.65
    split: bool = True


class Detector:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()

    def process(self, bgr: np.ndarray) -> Result:
        cfg = self.settings
        # 沿用 Lec2 的等比缩小，限制大图运算量，输出框映射回原图。
        height, width = bgr.shape[:2]
        scale = min(1, 1440 / max(height, width))
        if scale < 1:
            bgr = cv2.resize(
                bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
        corrected = correct_light(bgr, cfg.exposure)
        filtered, edges, binary = segment(corrected, cfg.sensitivity)
        h, w = binary.shape
        min_area = max(45, cfg.min_area * h * w / (1280 * 720))
        separated = np.zeros_like(binary)
        boxes = []
        for contour in outlines(binary):
            if not min_area <= cv2.contourArea(contour) <= h * w * 0.40:
                continue
            pieces = split_contact(contour, min_area) if cfg.split else [contour]
            kinds = [classify(c, edges, filtered, cfg.screw_ratio) for c in pieces]
            # 两边都像零件才接受试切，防止切掉一体式螺钉的头部。
            if len(pieces) > 1 and None in kinds:
                pieces = [contour]
                kinds = [classify(contour, edges, filtered, cfg.screw_ratio)]
            for piece, kind in zip(pieces, kinds):
                cv2.drawContours(separated, [piece], -1, 255, -1)
                if kind is None:
                    continue
                x, y, bw, bh = cv2.boundingRect(piece)
                x0, y0 = round(x * width / w), round(y * height / h)
                x1, y1 = round((x + bw) * width / w), round((y + bh) * height / h)
                boxes.append(Box(kind, (x0, y0, x1 - x0, y1 - y0)))
        boxes.sort(key=lambda box: (box.xywh[1], box.xywh[0]))
        return Result(
            boxes,
            dict(
                corrected=corrected,
                filtered=filtered,
                binary=binary,
                separated=separated,
            ),
        )
