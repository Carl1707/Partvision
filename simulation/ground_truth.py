import cv2
import numpy as np

from vision.detector import Box


class Projector:
    """Perspective projection of actual mesh vertices, including sloped screws."""

    def __init__(self, m, d, parts):
        self.parts = parts
        self.xy = np.array([(p.x, p.y) for p in parts])
        self.verts = []
        for i in range(len(parts)):
            g = m.geom(f"p{i}").id
            mesh = m.geom_dataid[g]
            start = m.mesh_vertadr[mesh]
            self.verts.append(
                m.mesh_vert[start : start + m.mesh_vertnum[mesh]]
                @ d.geom_xmat[g].reshape(3, 3).T
                + d.geom_xpos[g]
            )

    def project(self, d, w, h, quad):
        cam = d.cam_xpos[0]
        rot = d.cam_xmat[0].reshape(3, 3)
        f = h / (2 * np.tan(np.pi / 8))
        ids = np.where(
            ((self.xy >= quad.min(0) - 0.06) & (self.xy <= quad.max(0) + 0.06)).all(1)
        )[0]
        boxes = []
        for i in ids:
            v = (self.verts[i] - cam) @ rot
            uv = v[:, :2] / -v[:, 2:] * [f, -f] + [w / 2, h / 2]
            x, y, b, t = cv2.boundingRect(uv.astype("f"))
            left, top = max(0, x), max(0, y)
            bw, bh = min(w, x + b) - left, min(h, y + t) - top
            if bw > 0 and bh > 0 and bw * bh >= 0.7 * b * t:
                boxes.append(Box(self.parts[i].kind, (left, top, bw, bh)))
        return boxes
