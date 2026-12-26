"""Instance IDs follow layout order (1-based). Zero denotes the background."""

import cv2
import numpy as np

from vision.detector import Box


class Projector:
    def __init__(self, m, d, parts):
        self.parts = parts
        self.xy = np.array([(p.x, p.y) for p in parts])
        self.verts = []
        self.faces = []
        self.ids = np.r_[m.geom_bodyid, 0].astype(np.int32)
        # Seat the actual rotated mesh on its support, including tilted parts.
        for i, p in enumerate(parts):
            g = m.geom(f"p{i}").id
            mesh = m.geom_dataid[g]
            start = m.mesh_vertadr[mesh]
            v = (
                m.mesh_vert[start : start + m.mesh_vertnum[mesh]]
                @ d.geom_xmat[g].reshape(3, 3).T
                + d.geom_xpos[g]
            )
            delta = p.base - v[:, 2].min()
            m.body_pos[i + 1, 2] += delta
            v[:, 2] += delta
            self.verts.append(v)
            start = m.mesh_faceadr[mesh]
            self.faces.append(m.mesh_face[start : start + m.mesh_facenum[mesh]])

    def segment(self, renderer, *, packed=False):
        # MuJoCo encodes segid+1 as RGB. Encode the body directly so all
        # details of a part share its ID without a full-frame geometry lookup.
        import mujoco as mj

        scene = renderer.scene
        geoms = scene.geoms[: scene.ngeom]
        saved = [g.segid for g in geoms]
        flags = scene.flags.copy()
        try:
            for g in geoms:
                g.segid = int(self.ids[g.objid]) - 1
            scene.flags[mj.mjtRndFlag.mjRND_SEGMENT] = True
            scene.flags[mj.mjtRndFlag.mjRND_IDCOLOR] = True
            rgb = renderer.render()
        finally:
            scene.flags[:] = flags
            for g, value in zip(geoms, saved):
                g.segid = value
        if packed:
            return rgb
        # Decode ID colors into little-endian int32 without channel-sized temporaries.
        mask = np.zeros(rgb.shape[:2], dtype="<i4")
        cv2.mixChannels(
            [rgb], [mask.view(np.uint8).reshape(*mask.shape, 4)], [0, 0, 1, 1, 2, 2]
        )
        return mask

    def project(self, d, w, h, quad, mask, render_group):
        camera = d.cam_xpos[0]
        rotation = d.cam_xmat[0].reshape(3, 3)
        f = h / (2 * np.tan(np.pi / 8))
        ids = np.where(
            ((self.xy >= quad.min(0) - 0.07) & (self.xy <= quad.max(0) + 0.07)).all(1)
        )[0]
        boxes, ignored, instances = [], [], []
        regions = {}
        batches = []
        for i in ids:
            v = (self.verts[i] - camera) @ rotation
            uv = v[:, :2] / -v[:, 2:] * [f, -f] + [w / 2, h / 2]
            x, y, b, t = cv2.boundingRect(uv.astype("f"))
            left, top = max(0, x), max(0, y)
            right, bottom = min(w, x + b), min(h, y + t)
            if right <= left or bottom <= top:
                continue
            roi = np.s_[max(0, top - 2) : bottom + 2, max(0, left - 2) : right + 2]
            regions[i] = (uv, x, y, b, t, left, top, right, bottom, roi)
            # Only re-render if another instance might hide pixels in this region.
            other = mask[roi]
            if np.any((other != 0) & (other != i + 1)):
                for batch in batches:
                    if all(
                        right + 4 <= regions[j][5]
                        or bottom + 4 <= regions[j][6]
                        or left >= regions[j][7] + 4
                        or top >= regions[j][8] + 4
                        for j in batch
                    ):
                        batch.append(i)
                        break
                else:
                    batches.append([i])
        isolated = {}
        for batch in batches:
            single = render_group(np.array(batch) + 1)
            for i in batch:
                # Decode only the local rectangle on extra occlusion passes.
                color = tuple(int(i + 1).to_bytes(3, "little"))
                isolated[i] = cv2.countNonZero(
                    cv2.inRange(single[regions[i][-1]], color, color)
                )
        for i, (uv, x, y, b, t, left, top, right, bottom, roi) in regions.items():
            visible = (mask[roi] == i + 1).astype(np.uint8)
            area = cv2.countNonZero(visible)
            p = self.parts[i]
            inside = max(area, isolated.get(i, 0))
            full = inside
            # Estimate off-screen pixels separately. They are not mutual occlusion.
            if (right - left) * (bottom - top) < b * t:
                silhouette = np.zeros((t, b), np.uint8)
                points = np.rint(uv - [x, y]).astype(np.int32)
                # Triangles entirely in frame cannot contribute to off-screen area.
                outside = (
                    (points[:, 0] < left - x)
                    | (points[:, 0] >= right - x)
                    | (points[:, 1] < top - y)
                    | (points[:, 1] >= bottom - y)
                )
                faces = self.faces[i]
                for tri in points[faces[outside[faces].any(axis=1)]]:
                    cv2.fillConvexPoly(silhouette, tri, 1)
                silhouette[top - y : bottom - y, left - x : right - x] = 0
                full += cv2.countNonZero(silhouette)
            if not inside:
                continue
            occlusion = 1 - area / inside
            skip = not area or inside < 0.7 * full or occlusion >= 0.5
            rect = None
            if area:
                u, v, bw, bh = cv2.boundingRect(visible)
                rect = (roi[1].start + u, roi[0].start + v, bw, bh)
                (ignored if skip else boxes).append(Box(p.kind, rect))
            instances.append(
                {
                    "id": int(i + 1),
                    "kind": p.kind,
                    "style": p.style,
                    "full_area": full,
                    "in_frame_area": inside,
                    "visible_area": area,
                    "occlusion": occlusion,
                    "xywh": rect,
                    "ignored": skip,
                }
            )
        return {
            "truth": boxes,
            "ignored": ignored,
            "instances": instances,
            "mask": mask,
        }
