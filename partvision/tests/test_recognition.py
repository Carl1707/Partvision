"""识别与 Tk 界面输入输出回归测试，不打开窗口或真实摄像头。"""

import csv
import tempfile
import unittest
from pathlib import Path
from threading import Event, get_ident
from unittest.mock import patch

import cv2
import numpy as np

from recognition_gui import demo
from recognition_gui.inputs import read_image, simulation_frames, video_frames
from recognition_gui.rendering import center, save_result
from partvision.settings import DEFAULT, ROOT
from partvision.sources.pipeline import Pipeline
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
                return image, {"truth": object()}

            def close(self):
                calls.append(("close", get_ident()))

        with patch("partvision.sources.simulation_camera.SimulationCamera", Camera):
            frames = simulation_frames(ROOT, lambda: 24, Event())
            try:
                self.assertIs(next(frames), image)
            finally:
                frames.close()
        self.assertEqual(DEFAULT, original)
        self.assertEqual(sizes, [(1920, 1080)])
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
                    read_image(ROOT / "assets" / "samples" / (name + ".png")), counts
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
                                    center(b)[0] / s - x, center(b)[1] / s - 150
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

    def test_export(self):
        image = demo.frame()
        result = Detector().process(image)
        with tempfile.TemporaryDirectory() as folder:
            stem = save_result(Path(folder), image, result)
            self.assertEqual(read_image(stem.with_suffix(".png")).shape, image.shape)
            with stem.with_suffix(".csv").open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), len(result.boxes))
            for row, box in zip(rows, result.boxes):
                self.assertEqual((int(row["中心X"]), int(row["中心Y"])), center(box))

    def test_video_sampling(self):
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "抽帧.avi")
            writer = cv2.VideoWriter(
                path, cv2.VideoWriter_fourcc(*"MJPG"), 20, (320, 180)
            )
            self.assertTrue(writer.isOpened())
            for i in range(10):
                writer.write(np.full((180, 320, 3), 20 * i, np.uint8))
            writer.release()
            frames = list(video_frames(path, lambda: 5, Event()))
            np.testing.assert_allclose(
                [im.mean() for im in frames], [0, 80, 160], atol=3
            )

    @patch("recognition_gui.inputs.cv2.VideoCapture")
    def test_camera_disconnect(self, capture):
        cap = capture.return_value
        cap.get.return_value = 30
        cap.grab.side_effect = [True, False]
        cap.retrieve.return_value = True, demo.frame()
        frames = video_frames(0, lambda: 8, Event())
        self.check_frame(next(frames), (3, 2, 2))
        with self.assertRaises(OSError):
            next(frames)
        cap.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
