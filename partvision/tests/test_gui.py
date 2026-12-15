import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from partvision.gui.window import Window
from partvision.image_io import write_image


class Desktop(unittest.TestCase):
    @patch("partvision.sources.pipeline.Detector.process", return_value=None)
    def test_controls(self, _process):
        app = QApplication.instance() or QApplication([])
        w = Window()
        self.addCleanup(w.close)
        w.show()

        def wait_for(cond):
            end = time.perf_counter() + 8
            while not cond() and time.perf_counter() < end:
                app.processEvents()
                time.sleep(0.005)
            self.assertTrue(cond())

        wait_for(lambda: w.frame is not None)
        w.overlay.click()
        w.locate(0.4, 0)
        wait_for(lambda: w.zone.text().startswith("B3"))
        w.toggle()
        self.assertEqual(w.counts[-1][1].text(), "—")
        for k in (1, 2, 0):
            w.page(k)
            app.processEvents()
        w.toggle()
        QTest.keyPress(w, Qt.Key_W)
        wait_for(lambda: w.frame.meta["xy"][1] > 0.01)
        QTest.keyRelease(w, Qt.Key_W)
        with tempfile.TemporaryDirectory() as tmp:
            pic = str(Path(tmp) / "frame.png")
            write_image(pic, w.frame.image)
            w.start("image", pic)
            wait_for(lambda: w.frame is not None)
            self.assertIsNone(w.frame.result)
            self.assertFalse(w.frame.meta)
            self.assertEqual(w.counts[-1][0].text(), "—")
            w.start("sim")
            wait_for(lambda: w.frame is not None)
            self.assertIn("truth", w.frame.meta)
