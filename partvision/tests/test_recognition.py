"""识别算法和工作台流水线回归测试。"""

import unittest
from threading import get_ident
from unittest.mock import patch

import cv2
import numpy as np

from partvision.settings import DEFAULT, ROOT
from partvision.sources.media import Media
from partvision.sources.pipeline import Pipeline
from partvision.tests import demo
from vision.detector import Detector
from vision.processing import otsu_threshold


class RecognitionTests(unittest.TestCase):
    def test_partvision_image_pipeline(self):
        path = ROOT / "assets" / "samples" / "课件轮廓.png"
        pipeline = Pipeline("image", str(path), DEFAULT)
        self.addCleanup(pipeline.close)
        frame = pipeline.ready.get(timeout=5)
        self.assertFalse(pipeline.error)
        self.assertEqual(frame.meta, {})
        self.assertIsNone(frame.metrics)
        self.assertEqual(
            sorted(b.kind for b in frame.result.boxes), [0, 0, 1, 1, 2, 2, 2, 2]
        )
        self.assertEqual(
            set(frame.result.stages), {"corrected", "filtered", "binary", "separated"}
        )

    def test_local_simulation_lifecycle(self):
        calls = []
        sizes = []
        image = demo.frame()
        original = DEFAULT.copy()

        class Camera:
            def __init__(self, cfg):
                calls.append(("open", get_ident()))
                sizes.append((cfg["width"], cfg["height"]))

            def read(self, dt, opt):
                calls.append(("read", get_ident()))
                return image, {"truth": []}

            def close(self):
                calls.append(("close", get_ident()))

        with patch("partvision.sources.simulation_camera.SimulationCamera", Camera):
            pipeline = Pipeline("sim", None, DEFAULT)
            try:
                frame = pipeline.ready.get(timeout=5)
                self.assertIs(frame.image, image)
                self.assertIsNotNone(frame.metrics)
            finally:
                pipeline.close()
        self.assertEqual(DEFAULT, original)
        self.assertEqual(sizes, [(DEFAULT["width"], DEFAULT["height"])])
        self.assertEqual(calls[0][0], "open")
        self.assertEqual(calls[-1][0], "close")
        self.assertEqual(len({thread for _, thread in calls}), 1)

    def check_frame(self, image, expected):
        original = image.copy()
        result = Detector().process(image)
        self.assertTrue(np.array_equal(original, image))
        self.assertEqual(
            tuple(sum(b.kind == k for b in result.boxes) for k in range(3)), expected
        )
        h, w = image.shape[:2]
        for b in result.boxes:
            x, y, bw, bh = b.xywh
            self.assertTrue(0 <= x < x + bw <= w and 0 <= y < y + bh <= h)
        return result

    def test_otsu(self):
        rng = np.random.default_rng(17)
        for im in [
            np.zeros((20, 20), np.uint8),
            rng.integers(0, 256, (320, 240), dtype=np.uint8),
        ]:
            threshold, _ = cv2.threshold(im, 0, 255, cv2.THRESH_OTSU)
            self.assertEqual(otsu_threshold(im), threshold)

    def test_samples(self):
        for name, counts in [
            ("课件轮廓", (2, 2, 4)),
            ("木纹仿真", (4, 4, 1)),
            ("课程硬币", (10, 0, 0)),
        ]:
            with self.subTest(name=name):
                self.check_frame(
                    Media("image", ROOT / "assets" / "samples" / (name + ".png")).image,
                    counts,
                )

    def test_contact_rotation_and_scale(self):
        for t in [0, 1, 2, 4]:
            for s in [0.4, 0.6, 0.8, 1, 1.5, 2.5]:
                with self.subTest(t=t, scale=s):
                    im = cv2.resize(
                        demo.frame(t), None, fx=s, fy=s, interpolation=cv2.INTER_AREA
                    )
                    result = self.check_frame(im, (3, 2, 2))
                    for x in (155, 297):
                        self.assertTrue(
                            any(
                                b.kind == 0
                                and np.hypot(
                                    (b.xywh[0] + b.xywh[2] // 2) / s - x,
                                    (b.xywh[1] + b.xywh[3] // 2) / s - 150,
                                )
                                < 8
                                for b in result.boxes
                            )
                        )

    def test_light_and_background(self):
        for gain, bias in [(0.26, 0), (0.5, 120), (0.65, 115), (1.3, 15)]:
            self.check_frame(
                cv2.convertScaleAbs(demo.frame(), alpha=gain, beta=bias), (3, 2, 2)
            )
        self.check_frame(255 - demo.frame(), (3, 2, 2))
        for level in [0, 128, 255]:
            self.check_frame(np.full((480, 640, 3), level, np.uint8), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
