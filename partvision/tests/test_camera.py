import os
import time
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtWidgets import QApplication

from partvision.gui.window import Window
from partvision.settings import DEFAULT
from partvision.sources.usb_camera import USBCamera
from vision.detector import Box, Result


class CameraTests(unittest.TestCase):
    def test_default_frame_rates(self):
        from partvision.sources.phone_camera import PhoneCamera

        self.assertEqual(DEFAULT["fps"], 60)
        source = Mock(
            cfg=DEFAULT.copy(), scrcpy="scrcpy", serial=None, pipe_name="test"
        )
        for mode, flag in (("screen", "--max-fps"), ("camera", "--camera-fps")):
            source.mode = mode
            for fps in (60, 30):
                source.cfg = DEFAULT.copy()
                if fps == 30:
                    source.cfg["phone_fps"] = fps
                self.assertIn(f"{flag}={fps}", PhoneCamera._command(source))

    @patch("partvision.sources.usb_camera.cv2.VideoCapture")
    def test_adapter(self, open_device):
        dev = open_device.return_value
        dev.isOpened.return_value = False
        with self.assertRaises(RuntimeError):
            USBCamera(4, DEFAULT)
        dev.release.assert_called_once()
        dev.reset_mock()
        dev.isOpened.return_value = True
        camera = USBCamera(4, DEFAULT)
        try:
            for shape in [(60, 80), (60, 80, 3), (60, 80, 4)]:
                dev.read.return_value = (True, np.zeros(shape, np.uint8))
                img, meta = camera.read(0.02, DEFAULT)
                self.assertEqual(img.shape, (60, 80, 3))
                self.assertEqual(meta, {})
            dev.read.return_value = (False, None)
            with self.assertRaises(RuntimeError):
                camera.read(0.02, DEFAULT)
        finally:
            camera.close()
        dev.release.assert_called_once()

    @patch("partvision.sources.pipeline.Detector")
    @patch("partvision.sources.phone_camera.PhoneCamera")
    def test_camera_page(self, phone_cls, detector):
        app = QApplication.instance() or QApplication([])
        phone = phone_cls.return_value
        phone.read.return_value = (np.zeros((240, 320, 3), np.uint8), {})
        phone.tap.return_value = True
        process = detector.return_value.process
        process.return_value = None
        w = Window(3)
        self.addCleanup(w.close)
        w.show()

        def wait(check):
            limit = time.monotonic() + 5
            while not check() and time.monotonic() < limit:
                app.processEvents()
                time.sleep(0.005)
            self.assertTrue(check())

        wait(lambda: w.frame is not None)
        phone_cls.assert_called_once()
        self.assertTrue(w.camera_page.isVisible())
        self.assertFalse(w.ctrl.isVisible())
        self.assertFalse(w.overlay.isVisible())
        self.assertFalse(w.map.isVisible())
        self.assertTrue(w.camera_source.isVisible())
        self.assertTrue(w.camera_split.isVisible())
        labels = [w.source.itemText(i) for i in range(w.source.count())]
        self.assertIn("手机摄像头", labels)
        self.assertEqual(sum("摄像头" in label for label in labels), 1)
        w.camera_split.click()
        wait(lambda: not w.frame.split)
        self.assertFalse(w.split.isChecked())

        def values():
            return [v.text() for v in w.camera_page.values]

        self.assertEqual(values(), ["—"] * 4)
        process.return_value = Result([])
        wait(lambda: values() == ["0"] * 4)
        process.return_value = Result([Box(i, (20, 10, 20, 20)) for i in [2, 0, 2]])
        wait(lambda: values() == ["1", "0", "2", "3"])
        self.assertEqual(
            w.camera_page.positions.model.rows, [(2, 30, 20), (0, 30, 20), (2, 30, 20)]
        )
        w.camera_page.tap.emit(0.5, 0.25)
        phone.tap.assert_called_once()
        self.assertAlmostEqual(phone.tap.call_args.args[0], 0.5)
        self.assertAlmostEqual(phone.tap.call_args.args[1], 0.25)
        phone.read.side_effect = RuntimeError("断开")
        wait(lambda: w.camera_page.state.text() == "设备不可用")
        self.assertEqual(values(), ["—"] * 4)
        self.assertIsNone(w.camera_page.view.arr)
        self.assertEqual(w.camera_page.positions.model.rowCount(), 0)
        with patch("partvision.sources.simulation_camera.SimulationCamera") as sim:
            sim.return_value.read.return_value = (np.zeros((120, 160, 3), np.uint8), {})
            w.camera_source.activated.emit(0)
            wait(lambda: w.frame is not None)
            self.assertTrue(w.ctrl.isVisible())
            self.assertTrue(w.overlay.isVisible())
            self.assertTrue(w.split.isVisible())
            self.assertFalse(w.frame.split)
            self.assertFalse(w.camera_page.isVisible())
            phone.close.assert_called_once()
            phone.read.side_effect = None
            phone.read.return_value = (np.zeros((240, 320, 3), np.uint8), {})
            w.source.activated.emit(1)
            wait(lambda: w.frame is not None)
            self.assertTrue(w.camera_page.isVisible())
            self.assertEqual(phone_cls.call_count, 2)
            w.close()
            self.assertGreaterEqual(phone.close.call_count, 2)
