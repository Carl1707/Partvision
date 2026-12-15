"""可重复的像素测试场景。所有形状只用于构造输入图像，检测器看不到绘图参数。"""

import cv2
import numpy as np


def polygon(center, points, angle):
    matrix = cv2.getRotationMatrix2D((0, 0), angle, 1)[:, :2]
    return np.rint(np.asarray(points) @ matrix.T + center).astype(np.int32)


def frame(t=0.0):
    # 三类零件，左上角两枚硬币轻微接触。亮度、位置及方向随时间缓慢变化。
    x = np.linspace(0, 1, 960)
    gray = 170 + 45 * x + 30 * np.sin(0.8 * t)
    image = np.empty((540, 960, 3), np.uint8)
    image[:] = np.column_stack([gray, gray + 3, gray + 6])
    offset = round(42 * np.sin(t))
    for cx, cy in [(155, 150), (297, 150), (775, 370 + offset)]:
        cv2.circle(image, (cx, cy), 72, (45, 118, 169), -1, cv2.LINE_AA)
        cv2.circle(image, (cx, cy), 65, (69, 152, 209), 2, cv2.LINE_AA)
    hexagon = [(55 * np.cos(a), 55 * np.sin(a)) for a in np.arange(6) * np.pi / 3]
    for center in [(510, 150 + offset), (190, 387)]:
        pts = polygon(center, hexagon, 25 * t + 15)
        cx, cy = center
        background = image[cy, cx].tolist()
        cv2.fillConvexPoly(image, pts, (101, 88, 74), cv2.LINE_AA)
        cv2.circle(image, center, 25, background, -1, cv2.LINE_AA)
    screw = [
        (-75, -14),
        (62, -14),
        (62, -31),
        (85, -31),
        (85, 31),
        (62, 31),
        (62, 14),
        (-75, 14),
        (-92, 0),
    ]
    for center, angle in [((760, 145), 55 + t * 35), ((445, 385), -20 - t * 15)]:
        pts = polygon(center, screw, angle)
        cv2.fillPoly(image, [pts], (75, 66, 58), cv2.LINE_AA)
        for i in range(-65, 58, 11):
            a, b = polygon(center, [(i, -13), (i + 7, 13)], angle)
            cv2.line(image, a, b, (116, 105, 92), 2, cv2.LINE_AA)
    return image
