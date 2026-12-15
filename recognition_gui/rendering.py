"""同一帧的图像显示、标注与 CSV 导出。"""

import csv
from datetime import datetime
from functools import lru_cache

import cv2
from PIL import Image, ImageDraw, ImageFont

from vision.detector import NAMES

COLORS = ("#A35B06", "#1264BE", "#08775B")
VIEWS = {
    "识别结果": None,
    "原图": "raw",
    "光照校正": "corrected",
    "中值滤波": "filtered",
    "二值边缘": "binary",
    "分离区域": "separated",
}


@lru_cache(maxsize=16)
def label_font(size):
    try:
        return ImageFont.truetype("simsun.ttc", size), NAMES
    except OSError:
        return ImageFont.load_default(), ("Coin", "Nut", "Screw")


def center(box):
    x, y, w, h = box.xywh
    return x + w // 2, y + h // 2


def render(bgr, result, view="识别结果", size=None):
    key = VIEWS[view]
    src = result.stages[key] if key in result.stages else bgr
    h, w = src.shape[:2]
    if size:
        scale = min(size[0] / w, size[1] / h)
        src = cv2.resize(
            src,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
        )
    image = Image.fromarray(
        cv2.cvtColor(src, cv2.COLOR_BGR2RGB) if src.ndim == 3 else src
    )
    if key is not None:
        return image
    draw = ImageDraw.Draw(image)
    sx, sy = image.width / w, image.height / h
    fs = max(13, round(image.width / 75))
    font, labels = label_font(fs)
    for i, box in enumerate(result.boxes, 1):
        x, y, bw, bh = box.xywh
        left, top = round(x * sx), round(y * sy)
        color = COLORS[box.kind]
        draw.rectangle(
            (left, top, round((x + bw) * sx), round((y + bh) * sy)),
            outline=color,
            width=max(2, fs // 7),
        )
        cx, cy = center(box)
        u, v = round(cx * sx), round(cy * sy)
        draw.ellipse((u - 3, v - 3, u + 3, v + 3), fill=color, outline="white")
        label = f"{i} {labels[box.kind]}"
        tw = int(draw.textlength(label, font=font)) + 10
        tx = max(0, min(left, image.width - tw))
        ty = top - fs - 8 if top >= fs + 8 else top
        draw.rectangle((tx, ty, tx + tw, ty + fs + 7), fill=color)
        draw.text((tx + 5, ty + 1), label, font=font, fill="white")
    return image


def save_result(folder, bgr, result):
    folder.mkdir(parents=True, exist_ok=True)
    stem = folder / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    render(bgr, result).save(stem.with_suffix(".png"))
    with stem.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["编号", "类别", "中心X", "中心Y", "左", "上", "宽", "高"])
        for i, box in enumerate(result.boxes, 1):
            writer.writerow([i, NAMES[box.kind], *center(box), *box.xywh])
    return stem
