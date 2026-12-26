import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from partvision.evaluation.metrics import score, summary
from partvision.image_io import write_image
from partvision.settings import DEFAULT
from partvision.simulation.scene_builder import layout
from partvision.sources.media import Media
from partvision.sources.simulation_camera import SimulationCamera
from vision.detector import Box


class Tests(unittest.TestCase):
    def test_fixed_layout(self):
        ps = layout(42, 72)
        self.assertEqual(ps, layout(42, 72))
        self.assertNotEqual(ps, layout(43, 72))
        self.assertEqual(len(ps), 864)
        self.assertEqual(len({(p.kind, p.variant) for p in ps}), 9)
        self.assertAlmostEqual(
            np.hypot(ps[0].x - ps[1].x, ps[0].y - ps[1].y), ps[0].radius + ps[1].radius
        )

    def test_score(self):
        a = Box(0, (10, 20, 30, 40))
        b = Box(1, a.xywh)
        self.assertEqual(score([a], [a, a])[:3], (1, 1, 0))
        self.assertEqual(score([a], [b])[:3], (0, 1, 1))
        self.assertEqual(summary([score([a], [a])])[2], "100.0%")

    def test_media(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = np.full((48, 64, 3), 80, np.uint8)
            pic = str(Path(tmp) / "图片.png")
            vid = str(Path(tmp) / "clip.avi")
            write_image(pic, a)
            src = Media("image", pic)
            np.testing.assert_array_equal(src.read(0, {})[0], a)
            src.close()
            out = cv2.VideoWriter(vid, cv2.VideoWriter_fourcc(*"MJPG"), 24, (64, 48))
            out.write(a)
            out.release()
            src = Media("video", vid)
            for _ in range(2):
                self.assertEqual(src.read(0, {})[0].shape, a.shape)
            src.close()

    def test_render(self):
        cam = SimulationCamera(DEFAULT)
        try:
            intensity = []
            for y in [1.2, 0, -1.2]:
                for x in [-1.8, -0.6, 0.6, 1.8]:
                    a, m = cam.read(0, dict(DEFAULT, mode=2, target=(x, y)))
                    self.assertEqual(a.shape, (720, 1280, 3))
                    self.assertTrue(m["truth"])
                    for box in m["truth"]:
                        u, v, w, h = box.xywh
                        self.assertTrue(
                            0 <= u < u + w <= 1280 and 0 <= v < v + h <= 720
                        )
                    if x == -1.8:
                        intensity.append(a.mean())
            self.assertTrue(intensity[0] > intensity[1] > intensity[2])
            for mode in range(3):
                for tilt in [-25, 25]:
                    a, m = cam.read(
                        0.03,
                        dict(
                            DEFAULT,
                            mode=mode,
                            height_m=0.48,
                            tilt_deg=tilt,
                            target=(2.4, 1.8),
                        ),
                    )
                    self.assertTrue(np.all(abs(m["quad"]) <= [2.40001, 1.80001]))
            # Instance rendering is used only as an independent projection check.
            opt = dict(DEFAULT, mode=2, target=(0.4, 0), tilt_deg=20)
            a, m = cam.read(0, opt)
            cam.r.enable_segmentation_rendering()
            seg = cam.r.render()[:, :, 0]
            cam.r.disable_segmentation_rendering()
            np.testing.assert_array_equal(m["mask"], cam.gt.ids[seg])
            self.assertGreater(m["mask"].max(), 255)
            # Check that ID rendering leaves the normal RGB pass intact.
            repeated, _ = cam.read(0, dict(opt, include_truth=False))
            np.testing.assert_array_equal(a, repeated)
            for box in m["truth"]:
                u, v, w, h = box.xywh
                geometries = seg[v : v + h, u : u + w]
                self.assertGreater(np.mean(geometries >= 12), 0.04)
        finally:
            cam.close()


if __name__ == "__main__":
    unittest.main()
