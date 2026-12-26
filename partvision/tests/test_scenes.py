import unittest

import numpy as np

from partvision.evaluation.metrics import score
from partvision.settings import DEFAULT
from partvision.simulation.flight import overview, project, unproject
from partvision.simulation.scene_builder import (
    CLEARANCE,
    FLAT_STYLES,
    PAIRS,
    STYLES,
    layout,
)
from partvision.simulation.table import zone
from partvision.simulation.trajectory import DIST, Motion
from partvision.sources.simulation_camera import SimulationCamera
from vision.detector import Box


class Scenes(unittest.TestCase):
    def test_layout_levels(self):
        for level in range(3):
            parts = layout(42, DEFAULT["per_tile"], level)
            self.assertEqual(len(parts), 1944)
            styles = STYLES if level == 2 else FLAT_STYLES
            self.assertEqual({p.style for p in parts}, set(sum(styles, ())))
            if level < 2:
                self.assertTrue(
                    all(
                        p.base == 0 and p.pose == (np.pi / 2 if p.kind == 2 else 0)
                        for p in parts
                    )
                )
                self.assertNotIn("flange", {p.style for p in parts})
                # Check every pair, including across tile boundaries.
                x, y, r = np.array([(p.x, p.y, p.radius) for p in parts]).T
                for i in range(1, len(parts)):
                    gap = np.hypot(x[:i] - x[i], y[:i] - y[i]) - r[:i] - r[i]
                    if level == 1 and i % 6 == 1:
                        self.assertAlmostEqual(
                            gap[-1],
                            -0.004 * sum(p.kind == 2 for p in parts[i - 1 : i + 1]),
                        )
                        gap = gap[:-1]
                    self.assertTrue(np.all(gap >= CLEARANCE - 1e-10))
            if level:
                for i, kinds in enumerate(PAIRS):
                    a, b = parts[i * 6 : i * 6 + 2]
                    self.assertEqual((a.kind, b.kind), kinds)
                    self.assertEqual(a.finish, b.finish)
                    distance = np.hypot(a.x - b.x, a.y - b.y)
                    if level == 1:
                        self.assertAlmostEqual(
                            distance, a.radius + b.radius - 0.004 * kinds.count(2)
                        )
                        for screw, partner in ((a, b), (b, a)):
                            if screw.kind == 2:
                                direction = np.array(
                                    [np.cos(screw.angle), np.sin(screw.angle)]
                                )
                                self.assertLess(
                                    direction
                                    @ [partner.x - screw.x, partner.y - screw.y],
                                    0,
                                )
                    else:
                        self.assertLess(distance, a.radius + b.radius)
                        self.assertGreater(b.base, 0)
            else:
                self.assertFalse(any(p.base for p in parts))
        with self.assertRaises(ValueError):
            layout(42, 72, 3)

    def test_crowded_tile_retry(self):
        self.assertEqual(len(layout(17, 162, 1)), 1944)

    def test_soft_shadows(self):
        import cv2

        from partvision.simulation.scene_builder import texture

        cam = SimulationCamera(dict(DEFAULT, per_tile=2, complexity=0))
        self.addCleanup(cam.close)
        self.assertFalse(cam.m.light_castshadow.any())
        # The same column shares a surface, but each row has its own shadows.
        base = cv2.imdecode(np.frombuffer(texture(0), np.uint8), cv2.IMREAD_COLOR)[
            :, :, ::-1
        ]
        n = base.shape[0]
        for row in range(3):
            tex = cam.m.texture(f"t0_{row}").id
            start = cam.m.tex_adr[tex]
            rgb = cam.m.tex_data[start : start + base.size].reshape(base.shape)
            delta = base.astype(float) - rgb
            self.assertGreaterEqual(delta.min(), 0)
            self.assertLessEqual(delta.max(), 28)
            self.assertGreater(len(np.unique(delta)), 6)
            for part in cam.gt.parts[8 * row : 8 * row + 2]:
                x = round((part.x / 1.2 + 2) * n)
                y = round((1.5 - row - part.y / 1.2) * n)
                self.assertGreater(delta[y - 6 : y + 6, x - 6 : x + 6].max(), 5)

    def test_flight(self):
        motion = Motion()
        zones = set()
        for i in range(96):
            xy, _h, _a, _quad = motion.step(
                DIST[-1] / 95 / DEFAULT["speed"] if i else 0, DEFAULT
            )
            zones.add(zone(*xy))
            np.testing.assert_allclose(unproject(*project(xy)), xy, atol=0.01)
        self.assertEqual(len(zones), 12)

    def test_occlusion(self):
        cfg = dict(
            DEFAULT,
            width=640,
            height=360,
            complexity=2,
            mode=2,
            tilt_deg=0,
        )
        cam = SimulationCamera(cfg)
        self.addCleanup(cam.close)
        # Aim directly at a known coin stack.
        cfg["target"] = cam.gt.xy[0]
        im, meta = cam.read(0, cfg)
        self.assertEqual(overview(meta).shape, (620, 800, 3))
        self.assertEqual(meta["mask"].shape, im.shape[:2])
        ids = {item["id"]: item for item in meta["instances"]}
        self.assertGreater(ids[1]["occlusion"], 0.1)
        for i, item in ids.items():
            self.assertEqual(item["visible_area"], np.count_nonzero(meta["mask"] == i))
            self.assertGreaterEqual(item["full_area"], item["in_frame_area"])
            if item["occlusion"] >= 0.5:
                self.assertTrue(item["ignored"])
        self.assertNotIn("mask", cam.read(0, dict(cfg, include_truth=False))[1])

    def test_ignored(self):
        obj = Box(1, (20, 20, 20, 20))
        self.assertEqual(score([], [obj], [obj])[:3], (0, 0, 0))
        self.assertEqual(score([obj], [obj], [obj])[:3], (1, 0, 0))
