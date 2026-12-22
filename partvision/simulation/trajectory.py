import math

import numpy as np

from .table import HALF_X, HALF_Y, TILE


def route():
    points = []
    for i in range(3):
        d = 1 - 2 * (i % 2)
        y = (1 - i) * TILE
        points.extend([(x * d, y) for x in np.linspace(-1.5 * TILE, 1.5 * TILE, 217)])
        if i < 2:
            points.extend(
                [
                    (
                        d * (1.5 * TILE + 0.17 * math.sin(a)),
                        y - TILE / 2 + TILE / 2 * math.cos(a),
                    )
                    for a in np.linspace(0, math.pi, 96)[1:-1]
                ]
            )
    return np.array(points)


PATH = route()
DIST = np.r_[0, np.cumsum(np.linalg.norm(np.diff(PATH, axis=0), axis=1))]


class Motion:
    def __init__(self):
        self.distance = 0.0
        self.xy = PATH[0].copy()
        self.auto = True

    def step(self, dt, opt):
        if opt["mode"] in (0, 3):
            if not self.auto:
                self.distance = DIST[np.argmin(np.linalg.norm(PATH - self.xy, axis=1))]
            self.distance = (
                self.distance + dt * opt["speed"] * (2 if opt["mode"] == 3 else 1)
            ) % (DIST[-1] * 2)
            s = DIST[-1] - abs(self.distance - DIST[-1])
            self.xy = np.array([np.interp(s, DIST, a) for a in PATH.T])
        else:
            if opt["target"] is not None:
                self.xy = np.array(opt["target"], dtype=float)
            if opt["mode"] == 1:
                self.xy += np.asarray(opt["move"]) * dt * opt["speed"]
        self.auto = opt["mode"] in (0, 3)
        h = opt["height_m"]
        a = math.radians(opt["tilt_deg"])
        if opt["mode"] == 3:
            a = math.radians(25) * math.sin(self.distance * 4)
        elif self.auto:
            a *= math.sin(self.distance * 2.3)
            h *= 1 + 0.06 * math.sin(self.distance * 3)
        # Keep even the widest corner on the table.
        v = math.tan(math.pi / 8)
        u = v * opt["width"] / opt["height"]
        c = math.cos(a)
        s = math.sin(a)
        corners = np.array(
            [
                (dx * u * h / (c - dy * v * s), dy * v * h / (c * (c - dy * v * s)))
                for dx, dy in [(-1, 1), (1, 1), (1, -1), (-1, -1)]
            ]
        )
        self.xy = np.clip(
            self.xy,
            [-HALF_X, -HALF_Y] - corners.min(0),
            [HALF_X, HALF_Y] - corners.max(0),
        )
        return self.xy.copy(), h, a, corners + self.xy
