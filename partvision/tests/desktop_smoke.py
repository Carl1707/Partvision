"""Desktop integration checks for Windows CI and Linux with a display."""

import time
import tkinter as tk
import unittest

from partvision.settings import DEFAULT, ROOT
from partvision.simulation.flight import overview
from recognition_gui import demo
from recognition_gui.__main__ import enable_dpi
from recognition_gui.app import App
from recognition_gui.external import ExternalCamera
from recognition_gui.inputs import simulation_frames


class DesktopSmoke(unittest.TestCase):
    def test_external_process(self):
        camera = ExternalCamera(ROOT.parent)
        self.addCleanup(camera.close)
        for dt in (0, 0.1):
            frame, meta = camera.read(dt, DEFAULT)
            self.assertEqual(frame.shape, (DEFAULT["height"], DEFAULT["width"], 3))
            self.assertEqual(overview(meta).shape, (620, 800, 3))

    def test_tk_switch(self):
        enable_dpi()
        root = tk.Tk()
        app = App(root)
        self.addCleanup(app.close)
        for level in (1, 2):
            app.start("仿真", simulation_frames, (ROOT, level))
            deadline = time.monotonic() + 45
            while app.live and app.flight is None and time.monotonic() < deadline:
                root.update()
                time.sleep(0.01)
            self.assertIsNotNone(app.flight, app.status.get())
            self.assertEqual(app.photo.width(), app.canvas.winfo_width())
        app.still(demo.frame(), "单图")
        self.assertIsNone(app.flight)


if __name__ == "__main__":
    unittest.main(verbosity=2)
