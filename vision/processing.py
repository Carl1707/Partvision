"""课程图像处理方法与几何分类，只处理像素和轮廓。"""

from itertools import combinations

import cv2
import numpy as np

COIN, NUT, SCREW = range(3)


def correct_light(bgr, mode):
    """Lec5：指数变换压低亮部，反转输入输出后可提升暗部。"""
    if mode == "自动":
        level = np.median(cv2.cvtColor(bgr[::8, ::8], cv2.COLOR_BGR2GRAY))
        mode = "提亮" if level < 75 else "压暗" if level > 190 else "关闭"
    if mode == "关闭":
        return bgr.copy()
    f = np.arange(256, dtype=np.float32) / 255
    g = (np.power(5, f) - 1) / (5 - 1)
    if mode == "提亮":
        g = 1 - g[::-1]
    return cv2.LUT(bgr, np.rint(g * 255).astype(np.uint8))


def ellipse(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def otsu_threshold(gray):
    """自行实现 Otsu：遍历灰度分界，求使类间方差最大的阈值。"""
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    count = np.cumsum(hist, dtype=np.float64)
    total = np.cumsum(hist * np.arange(256))
    valid = (count > 0) & (count < count[-1])
    score = np.zeros(256)
    diff = total * count[-1] - total[-1] * count
    score[valid] = diff[valid] ** 2 / (count[valid] * (count[-1] - count[valid]))
    return int(score.argmax())


def segment(corrected, sensitivity):
    # Lec6、Lec10：去掉孤立噪点，保留轮廓。Lec9：从形态学梯度估计边缘阈值。
    filtered = cv2.medianBlur(corrected, 3)
    gray = cv2.cvtColor(filtered, cv2.COLOR_BGR2GRAY)
    gradient = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, ellipse(3))
    threshold = otsu_threshold(gradient)
    # 彩色 Canny 使用各通道中最强的梯度，保留亮度相近的金属与木板边界。
    high = np.clip(3.6 * threshold, 42, 165) * 100 / sensitivity
    edges = cv2.Canny(filtered, high * 0.55, high)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, ellipse(5))
    return filtered, edges, closed


def outlines(mask, offset=(0, 0)):
    return cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=offset
    )[0]


def geometry(contour):
    area = cv2.contourArea(contour)
    hull = cv2.convexHull(contour)
    short, long = sorted(cv2.minAreaRect(contour)[1])
    solidity = area / max(1, cv2.contourArea(hull))
    return short, long / max(short, 1), solidity


def split_contact(contour, min_area):
    """在两个相对凹点间试切。切口要比两侧零件窄，避免把螺钉头切下来。"""
    short, _, solidity = geometry(contour)
    if solidity > 0.94 or cv2.contourArea(contour) < 2 * min_area:
        return [contour]
    # 简化轮廓，减少锯齿状螺纹造成的局部凹点。
    poly = cv2.approxPolyDP(contour, max(1.5, short * 0.025), True)
    if len(poly) < 4:
        return [contour]
    try:
        defects = cv2.convexityDefects(poly, cv2.convexHull(poly, returnPoints=False))
    except cv2.error:  # 开放边缘折返时可能得到自交轮廓
        return [contour]
    if defects is None:
        return [contour]
    # OpenCV 4 和 5 的 Python 绑定返回不同维数的点集。
    vertices = poly.reshape(-1, 2)
    points = [
        vertices[i] for _, _, i, d in defects.reshape(-1, 4) if d / 256 > short * 0.12
    ]
    x, y, w, h = cv2.boundingRect(contour)
    for a, b in combinations(points[:8], 2):
        gap = np.linalg.norm(a - b)
        if gap > 0.65 * short:
            continue
        region = np.zeros((h, w), np.uint8)
        cv2.drawContours(region, [contour], -1, 255, -1, offset=(-x, -y))
        cv2.line(region, tuple(a - (x, y)), tuple(b - (x, y)), 0, 2)
        pieces = [c for c in outlines(region, (x, y)) if cv2.contourArea(c) >= min_area]
        if len(pieces) == 2 and all(geometry(c)[0] > gap * 1.4 for c in pieces):
            return pieces
    return [contour]


def central_hole(edges, contour):
    """找接近中心、近圆且大小合适的内边界，排除币面小字和外圈。"""
    x, y, w, h = cv2.boundingRect(contour)
    area = cv2.contourArea(contour)
    roi = edges[y : y + h, x : x + w]
    rings, _ = cv2.findContours(roi, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for ring in rings:
        inner = cv2.contourArea(ring)
        if not 0.075 * area < inner < 0.50 * area:
            continue
        (cx, cy), radius = cv2.minEnclosingCircle(ring)
        if (cx - w / 2) ** 2 + (cy - h / 2) ** 2 > (0.20 * min(w, h)) ** 2:
            continue
        # 币面花纹也可能围成环，但实际边界长而曲折。
        roundness = 4 * np.pi * inner / cv2.arcLength(ring, True) ** 2
        if inner / (np.pi * radius**2) > 0.62 and roundness > 0.45:
            return True
    return False


def partial_hole(filtered, edges, contour):
    """Lec10：局部霍夫圆补充不闭合的内孔，沿圆周检验真实灰度变化。"""
    x, y, w, h = cv2.boundingRect(contour)
    size = min(w, h)
    # 花纹密集时霍夫误检多。内外圈和倒角的边缘总长通常不超过五圈。
    if cv2.countNonZero(edges[y : y + h, x : x + w]) > 5 * np.pi * size:
        return False
    roi = cv2.cvtColor(filtered[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
    circles = cv2.HoughCircles(
        roi,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=size * 0.25,
        param1=95,
        param2=14,
        minRadius=int(0.15 * size),
        maxRadius=int(0.34 * size),
    )
    if circles is None:
        return False
    angles = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    for cx, cy, radius in circles[0][:5]:
        if np.hypot(cx - w / 2, cy - h / 2) > size * 0.23:
            continue
        # 在圆周上取 40 条短半径。字样只能支撑零散的弧，孔壁能支撑大半圈。
        radii = radius + np.arange(-2, 3)[:, None]
        ys = np.clip(np.rint(cy + np.sin(angles) * radii).astype(int), 0, h - 1)
        xs = np.clip(np.rint(cx + np.cos(angles) * radii).astype(int), 0, w - 1)
        if np.mean(np.ptp(roi[ys, xs], axis=0) > 20) >= 0.68:
            return True
    return False


def classify(contour, edges, filtered, screw_ratio):
    short, ratio, solidity = geometry(contour)
    if short < 6 or solidity < 0.48:
        return None
    if screw_ratio <= ratio <= 7 and solidity >= 0.60:
        return SCREW
    if ratio > 1.62:
        return None
    if central_hole(edges, contour) or partial_hole(filtered, edges, contour):
        return NUT
    # 用凸包周长计算圆度，避免像素台阶对小圆的周长估计偏大。
    hull = cv2.convexHull(contour)
    circularity = 4 * np.pi * cv2.contourArea(contour) / cv2.arcLength(hull, True) ** 2
    if circularity >= 0.81 and ratio < 1.32:
        return COIN
    return None
