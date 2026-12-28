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
    screw_ratio: float = 1.12  # 螺钉长宽比下限
    split: bool = True


class Detector:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()

    def process(self, bgr: np.ndarray) -> Result:
        """处理一帧图像，返回原图坐标下的检测框及处理尺寸下的中间图。"""
        cfg = self.settings
        original_shape = bgr.shape[:2]

        # 图像预处理。中值滤波在 segment 的第一步完成。
        resized = _resize_for_detection(bgr)
        corrected = correct_light(resized, cfg.exposure)

        # 边缘检测与区域分割。闭运算前的边缘用于查孔，闭运算后提取外轮廓。
        filtered, edges, closed = segment(corrected, cfg.sensitivity)
        h, w = closed.shape
        min_area = max(45, cfg.min_area * h * w / (1280 * 720))
        max_area = h * w * 0.40

        separated = np.zeros_like(closed)
        boxes = []
        for contour in outlines(closed):
            if not min_area <= cv2.contourArea(contour) <= max_area:
                continue

            # 轻微粘连目标分离
            pieces = split_contact(contour, min_area) if cfg.split else [contour]

            # 特征提取与零件分类。试切后两侧都要能识别，否则按原轮廓重判。
            kinds = [classify(piece, edges, filtered, cfg.screw_ratio) for piece in pieces]
            if len(pieces) > 1 and None in kinds:
                pieces = [contour]
                kinds = [classify(contour, edges, filtered, cfg.screw_ratio)]

            # 零件定位与结果输出。分离图保留全部候选，检测框只记录有效零件。
            for piece, kind in zip(pieces, kinds):
                cv2.drawContours(separated, [piece], -1, 255, -1)
                if kind is not None:
                    xywh = _original_bounds(piece, closed.shape, original_shape)
                    boxes.append(Box(kind, xywh))

        boxes.sort(key=lambda box: (box.xywh[1], box.xywh[0]))
        return Result(
            boxes=boxes,
            stages=dict(
                corrected=corrected,
                filtered=filtered,
                binary=closed,
                separated=separated,
            ),
        )


def _resize_for_detection(bgr):
    """等比缩小大图，使处理图像的长边不超过 1440 像素。"""
    height, width = bgr.shape[:2]
    scale = 1440 / max(height, width)
    if scale >= 1:
        return bgr
    return cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def _original_bounds(contour, processed_shape, original_shape):
    """按缩放后的实际尺寸映射矩形两角，再计算原图中的宽高。"""
    h, w = processed_shape
    height, width = original_shape
    x, y, bw, bh = cv2.boundingRect(contour)
    x0, y0 = round(x * width / w), round(y * height / h)
    x1, y1 = round((x + bw) * width / w), round((y + bh) * height / h)
    return x0, y0, x1 - x0, y1 - y0
