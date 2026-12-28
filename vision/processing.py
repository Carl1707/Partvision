"""课程图像处理方法与几何分类，只处理像素和轮廓。"""

from itertools import combinations

import cv2
import numpy as np

COIN, NUT, SCREW = range(3)


# 图像预处理

def correct_light(bgr, mode):
    """指数变换压低亮部，反转输入输出后提升暗部。"""
    if mode == "自动":
        sample = cv2.cvtColor(bgr[::8, ::8], cv2.COLOR_BGR2GRAY)
        level = np.median(sample)
        mode = "提亮" if level < 75 else "压暗" if level > 190 else "关闭"
    if mode == "关闭":
        return bgr.copy()

    # 预先计算 256 个灰度级的映射，三个颜色通道共用同一张查找表。
    f = np.arange(256, dtype=np.float32) / 255
    g = (np.power(5, f) - 1) / (5 - 1)
    if mode == "提亮":
        g = 1 - g[::-1]
    return cv2.LUT(bgr, np.rint(g * 255).astype(np.uint8))


# 边缘检测与区域分割

def otsu_threshold(gray):
    """自行实现 Otsu：遍历灰度分界，求使类间方差最大的阈值。"""
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    count = np.cumsum(hist, dtype=np.float64)
    gray_sum = np.cumsum(hist * np.arange(256))

    # 排除空类。所有分界共享的常数因子不影响最大值的位置。
    valid = (count > 0) & (count < count[-1])
    score = np.zeros(256)
    diff = gray_sum * count[-1] - gray_sum[-1] * count
    score[valid] = diff[valid] ** 2 / (count[valid] * (count[-1] - count[valid]))
    return int(score.argmax())


def segment(corrected, sensitivity):
    """依次返回中值滤波图、原始 Canny 边缘和闭运算后的边缘。"""
    # 保留彩色滤波结果，供边缘检测与局部霍夫圆检测共用。
    # 7×7 中值滤波抑制木纹等背景纹理，7×7 闭运算连接零件轮廓的断裂边缘。
    filtered = cv2.medianBlur(corrected, 7)

    # 在灰度图的形态学梯度上计算 Otsu 阈值。
    gray = cv2.cvtColor(filtered, cv2.COLOR_BGR2GRAY)
    gradient = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, ellipse(3))
    threshold = otsu_threshold(gradient)

    # 在彩色图上做 Canny，保留亮度相近但颜色不同的边界。
    high = np.clip(5.0 * threshold, 42, 165) * 100 / sensitivity
    low = high * 0.5
    edges = cv2.Canny(filtered, low, high)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, ellipse(7))
    return filtered, edges, closed


def ellipse(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def outlines(mask, offset=(0, 0)):
    """只取最外层轮廓，避免把螺母的内孔当成另一个零件。"""
    return cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=offset
    )[0]


# 轻微粘连目标分离

def split_contact(contour, min_area):
    """在凹点间试切，找不到两个符合尺寸要求的区域时保留原轮廓。"""
    short, _, solidity = geometry(contour)
    if solidity > 0.94 or cv2.contourArea(contour) < 2 * min_area:
        return [contour]

    points = _concave_points(contour, short)
    if len(points) < 2:
        return [contour]

    x, y, w, h = cv2.boundingRect(contour)
    for a, b in combinations(points[:8], 2):
        gap = np.linalg.norm(a - b)
        if gap > 0.65 * short:
            continue

        # 在局部掩膜上切开连接处，提取轮廓时恢复到整幅处理图的坐标。
        region = np.zeros((h, w), np.uint8)
        cv2.drawContours(region, [contour], -1, 255, -1, offset=(-x, -y))
        cv2.line(region, tuple(a - (x, y)), tuple(b - (x, y)), 0, 2)
        pieces = [c for c in outlines(region, (x, y)) if cv2.contourArea(c) >= min_area]

        # 两块面积相近且短边明显宽于切口，避免把螺钉头和杆部切开。
        if (
            len(pieces) == 2
            and all(cv2.contourArea(c) >= 0.30 * cv2.contourArea(contour) for c in pieces)
            and all(geometry(c)[0] > gap * 1.4 for c in pieces)
        ):
            return pieces
    return [contour]


def _concave_points(contour, short):
    """简化轮廓并筛选较深的凹点，减少螺纹和像素锯齿的干扰。"""
    epsilon = max(1.5, short * 0.025)
    poly = cv2.approxPolyDP(contour, epsilon, True)
    if len(poly) < 4:
        return []
    try:
        hull_indices = cv2.convexHull(poly, returnPoints=False)
        defects = cv2.convexityDefects(poly, hull_indices)
    except cv2.error:  # 开放边缘折返时可能得到自交轮廓
        return []
    if defects is None:
        return []

    # 统一 OpenCV 4 和 5 的点集形状。凸性缺陷深度的单位是 1/256 像素。
    vertices = poly.reshape(-1, 2)
    return [
        vertices[index]
        for _, _, index, depth in defects.reshape(-1, 4)
        if depth / 256 > short * 0.12
    ]


# 特征提取与零件分类

def geometry(contour):
    """返回旋转外接矩形的短边、长宽比和轮廓实心度，供分离与分类共用。"""
    short, long = sorted(cv2.minAreaRect(contour)[1])
    ratio = long / max(short, 1)
    hull = cv2.convexHull(contour)
    solidity = cv2.contourArea(contour) / max(1, cv2.contourArea(hull))
    return short, ratio, solidity


def central_hole(edges, contour):
    """找接近中心、近圆且大小合适的内边界，排除币面小字和外圈。"""
    x, y, w, h = cv2.boundingRect(contour)
    area = cv2.contourArea(contour)
    roi = edges[y : y + h, x : x + w]
    rings, _ = cv2.findContours(roi, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    for ring in rings:
        inner = cv2.contourArea(ring)
        if not 0.045 * area < inner < 0.50 * area:
            continue
        (cx, cy), radius = cv2.minEnclosingCircle(ring)
        distance_sq = (cx - w / 2) ** 2 + (cy - h / 2) ** 2
        if distance_sq > (0.25 * min(w, h)) ** 2:
            continue

        # 币面花纹也可能围成环，但实际边界长而曲折。
        roundness = 4 * np.pi * inner / cv2.arcLength(ring, True) ** 2
        fill_ratio = inner / (np.pi * radius**2)
        if fill_ratio > 0.45 and roundness > 0.35:
            return True
    return False


def partial_hole(filtered, edges, contour):
    """局部霍夫圆补充不闭合的内孔，沿圆周检验真实灰度变化。"""
    x, y, w, h = cv2.boundingRect(contour)
    size = min(w, h)
    # 花纹密集时霍夫误检多。内外圈和倒角的边缘总长通常不超过四圈。
    if cv2.countNonZero(edges[y : y + h, x : x + w]) > 4 * np.pi * size:
        return False

    roi = cv2.cvtColor(filtered[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
    circles = cv2.HoughCircles(
        roi,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=size * 0.30,
        param1=95,
        param2=12,
        minRadius=max(3, int(0.12 * size)),
        maxRadius=max(4, int(0.38 * size)),
    )
    if circles is None:
        return False

    angles = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    for cx, cy, radius in circles[0][:5]:
        if np.hypot(cx - w / 2, cy - h / 2) > size * 0.28:
            continue
        # 沿 40 个方向分别采样圆周内外 5 个点，检查灰度变化是否覆盖大半圈。
        radii = radius + np.arange(-2, 3)[:, None]
        ys = np.clip(np.rint(cy + np.sin(angles) * radii).astype(int), 0, h - 1)
        xs = np.clip(np.rint(cx + np.cos(angles) * radii).astype(int), 0, w - 1)
        contrast = np.ptp(roi[ys, xs], axis=0)
        if np.mean(contrast > 24) >= 0.50:
            return True
    return False


def classify(contour, edges, filtered, screw_ratio=1.12):
    """按顺序判断螺钉、螺母和硬币，无法识别时返回 None。"""
    short, ratio, solidity = geometry(contour)
    if short < 6 or solidity < 0.48:
        return None

    # 短螺钉的长宽比与螺母重叠，先查闭合内孔和局部霍夫圆，有孔判为螺母。
    if ratio <= 1.62:
        if central_hole(edges, contour) or partial_hole(filtered, edges, contour):
            return NUT

    # 排除孔洞后，剩余长条形目标按长宽比和实心度判断为螺钉。
    if screw_ratio <= ratio <= 7 and solidity >= 0.50:
        return SCREW

    # 硬币用凸包周长计算圆度，避免像素台阶使小圆的周长估计偏大。
    hull_perimeter = cv2.arcLength(cv2.convexHull(contour), True)
    circularity = 4 * np.pi * cv2.contourArea(contour) / hull_perimeter**2
    if circularity >= 0.78 and ratio < 1.32:
        return COIN
    return None
