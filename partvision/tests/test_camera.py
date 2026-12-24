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
    @patch("partvision.sources.usb_camera.cv2.VideoCapture")
    def test_camera_page(self, open_device, detector):
        app = QApplication.instance() or QApplication([])
        dev = open_device.return_value
        dev.read.return_value = True, np.zeros((240, 320, 3), np.uint8)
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
        open_device.assert_called_once_with(3)
        self.assertTrue(w.camera_page.isVisible())
        self.assertFalse(w.ctrl.isVisible())
        self.assertFalse(w.overlay.isVisible())
        self.assertFalse(w.map.isVisible())
        self.assertTrue(w.camera_source.isVisible())
        self.assertTrue(w.camera_split.isVisible())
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
        with patch("partvision.gui.window.QInputDialog.getInt", return_value=(0, False)):
            w.choose(1)
        self.assertEqual(w.pipe.path, 3)
        dev.read.return_value = False, None
        wait(lambda: w.camera_page.state.text() == "设备不可用")
        self.assertEqual(values(), ["—"] * 4)
        self.assertIsNone(w.camera_page.view.arr)
        with patch("partvision.sources.simulation_camera.SimulationCamera") as sim:
            sim.return_value.read.return_value = (np.zeros((120, 160, 3), np.uint8), {})
            w.camera_source.activated.emit(0)
            wait(lambda: w.frame is not None)
            self.assertTrue(w.ctrl.isVisible())
            self.assertTrue(w.overlay.isVisible())
            self.assertTrue(w.split.isVisible())
            self.assertFalse(w.frame.split)
            self.assertFalse(w.camera_page.isVisible())
            dev.release.assert_called_once()
            next_device = Mock()
            next_device.read.return_value = True, np.zeros((240, 320, 3), np.uint8)
            open_device.return_value = next_device
            with patch("partvision.gui.window.QInputDialog.getInt", return_value=(2, True)):
                w.source.activated.emit(1)
            wait(lambda: w.frame is not None)
            self.assertTrue(w.camera_page.isVisible())
            w.close()
            next_device.release.assert_called_once()
