"""Oblique overview, using the same camera pose and footprint as the BGR frame."""

import cv2
import numpy as np

from .table import HALF_X, HALF_Y, TILE
from .trajectory import PATH

CYAN = (209, 235, 72)
WHITE = (245, 245, 237)
AA = cv2.LINE_AA


def project(xy, z=0):
    xy = np.asarray(xy)
    x, y = xy[..., 0], xy[..., 1]
    return np.rint(
        np.stack([400 + 144 * x + 22 * y, 340 - 108 * y - 185 * z], axis=-1)
    ).astype(np.int32)


def unproject(u, v, *, clamp=False):
    y = (340 - v) / 108
    x = (u - 400 - 22 * y) / 144
    if clamp:
        return max(-HALF_X, min(x, HALF_X)), max(-HALF_Y, min(y, HALF_Y))
    if abs(x) <= HALF_X and abs(y) <= HALF_Y:
        return x, y


def camera_icon(meta):
    camera = meta["camera"]
    tip = project(camera, camera[2])
    rot = cv2.getRotationMatrix2D((0, 0), meta["angle"], 1)[:, :2]
    return tip, rot


def map_background(meta):
    im = np.full((620, 800, 3), (24, 17, 11), np.uint8)

    def text(s, pt, color=WHITE, size=0.8):
        cv2.putText(im, s, pt, cv2.FONT_HERSHEY_SIMPLEX, size, color, 2, AA)

    for row in range(3):
        for col, color in enumerate(
            [(132, 119, 99), (106, 85, 64), (70, 91, 121), (65, 53, 42)]
        ):
            points = project(
                (np.array([[0, 0], [1, 0], [1, -1], [0, -1]]) + [col - 2, 1.5 - row])
                * TILE
            )
            cv2.fillConvexPoly(
                im, points, tuple(int(c * (1.2 - 0.2 * row)) for c in color), AA
            )
            cv2.polylines(im, [points], True, (36, 26, 20), 3, AA)
            text("ABC"[row] + str(col + 1), points[0] + [10, 29], size=0.62)
    if "centers" in meta:
        pts = project(meta["centers"])
        im[pts[:, 1], pts[:, 0]] = WHITE
        im[pts[:, 1] + 1, pts[:, 0]] = WHITE
    route = project(meta.get("path", PATH))
    for i in range(0, len(route) - 1, 10):
        cv2.line(
            im, route[i], route[min(i + 5, len(route) - 1)], (191, 180, 160), 2, AA
        )
    return im


def overview(meta, background=None):
    im = map_background(meta) if background is None else background.copy()

    def text(s, pt, color=WHITE, size=0.8):
        cv2.putText(im, s, pt, cv2.FONT_HERSHEY_SIMPLEX, size, color, 2, AA)

    camera = meta["camera"]
    tip, rot = camera_icon(meta)
    quad = project(meta["quad"])
    shaded = im.copy()
    cv2.fillConvexPoly(shaded, quad, CYAN)
    cv2.addWeighted(shaded, 0.32, im, 0.68, 0, im)
    cv2.polylines(im, [quad], True, CYAN, 3, AA)
    for pt in quad:
        cv2.line(im, tip, pt, CYAN, 2, AA)
    cv2.line(im, tip, project(meta["xy"]), WHITE, 2, AA)
    for shape, color in [
        ([[-10, -15], [10, -15], [14, 0], [-14, 0]], CYAN),
        ([[-24, -43], [24, -43], [24, -15], [-24, -15]], WHITE),
    ]:
        pts = np.rint(np.array(shape) @ rot.T + tip).astype(np.int32)
        cv2.fillConvexPoly(im, pts, color, AA)
        cv2.polylines(im, [pts], True, (45, 32, 21), 2, AA)
    angle = meta["angle"]
    text("CAM  /  01", (26, 47), CYAN)
    text(f"H  {camera[2] * 100:.1f} cm     TILT  {angle:+.1f} deg", (310, 47))
    scale = 1.5 if meta.get("legacy") else 1
    text(f"X  {camera[0] / scale:+.2f} m    Y  {camera[1] / scale:+.2f} m", (27, 589))
    text(f"{HALF_X * 2 / scale:.1f} x {HALF_Y * 2 / scale:.1f} m", (595, 589), CYAN)
    return im
