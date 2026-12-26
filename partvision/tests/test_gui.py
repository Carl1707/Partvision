import csv
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from partvision.gui.window import Window
from partvision.image_io import write_image
from partvision.simulation.flight import project
from partvision.tests import demo


class Desktop(unittest.TestCase):
    @patch("partvision.sources.simulation_camera.SimulationCamera")
    def test_split_on_paused_frame_and_image(self, camera):
        app = QApplication.instance() or QApplication([])
        image = demo.frame()
        camera.return_value.read.return_value = (image, {})
        w = Window()
        self.addCleanup(w.close)
        w.show()

        def wait_count(total):
            end = time.monotonic() + 5
            while w.counts[-1][1].text() != str(total) and time.monotonic() < end:
                app.processEvents()
                time.sleep(0.005)
            self.assertEqual(w.counts[-1][1].text(), str(total), w.pipe.error)
            self.assertEqual(len(w.frame.result.boxes), total)
            self.assertEqual(w.positions.model.rowCount(), total)
            for row, box in zip(w.positions.model.rows, w.frame.result.boxes):
                x, y, width, height = box.xywh
                self.assertEqual(row, (box.kind, x + width // 2, y + height // 2))

        self.assertTrue(w.split.isChecked())
        wait_count(7)
        w.toggle()
        w.page(1)
        frame_id, records = w.frame.id, len(w.history)
        w.split.click()
        wait_count(6)
        self.assertTrue(w.pipe.paused)
        self.assertEqual(w.frame.id, frame_id)
        self.assertEqual(len(w.history), records)
        self.assertFalse(w.camera_split.isChecked())
        self.assertFalse(w.frame.split)
        # Pause immediately after a live toggle, before Qt receives the next frame.
        w.toggle()
        w.split.click()
        w.toggle()
        wait_count(7)
        self.assertEqual(w.frame.id, frame_id)
        w.split.click()
        wait_count(6)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "粘连.png")
            write_image(path, image)
            w.start("image", path)
            wait_count(6)
            w.split.click()
            wait_count(7)
            self.assertEqual(len(w.history), 1)
            self.assertTrue(w.frame.split)
            self.assertTrue(w.camera_split.isChecked())

    @patch("partvision.sources.pipeline.Detector.process", return_value=None)
    def test_controls(self, _process):
        app = QApplication.instance() or QApplication([])
        w = Window()
        self.addCleanup(w.close)
        w.resize(1000, 680)
        w.show()

        def wait_for(cond):
            end = time.perf_counter() + 30
            while not cond() and time.perf_counter() < end:
                app.processEvents()
                time.sleep(0.005)
            self.assertTrue(cond())

        wait_for(lambda: w.frame is not None)
        self.assertTrue(w.map.isVisible() and w.view.isVisible())
        self.assertEqual([w.mode.itemText(i) for i in range(w.mode.count())], ["自动巡航", "手动移动", "定点观察"])
        self.assertIsNotNone(w.map.arr)
        self.assertLess(w.map.x(), w.view.x())
        scroll = w.screens.currentWidget()
        self.assertGreater(scroll.verticalScrollBar().maximum(), 0)
        self.assertGreater(scroll.horizontalScrollBar().maximum(), 0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "巡航 记录.csv"
            with patch(
                "partvision.gui.window.QFileDialog.getSaveFileName",
                return_value=(str(path), ""),
            ):
                w.export()
            with path.open(encoding="utf-8-sig") as f:
                record = next(csv.DictReader(f))
            self.assertEqual(int(record["complexity"]), w.opt["complexity"])
            self.assertEqual(record["split"], "True")
        w.overlay.click()
        wait_for(lambda: "仿真真值" in w.positions.source.text())
        self.assertEqual(w.positions.model.rowCount(), len(w.frame.meta["truth"]))
        m = w.map
        wait_for(lambda: not m.rect_img.isEmpty())
        scale = m.rect_img.width() / m.arr.shape[1]

        def screen(pt):
            return (m.rect_img.topLeft() + pt * scale).toPoint()

        QTest.mouseClick(m, Qt.LeftButton, pos=screen(QPointF(*project((0.4, 0)))))
        wait_for(lambda: w.zone.text().startswith("B3"))
        self.assertEqual(w.mode.currentIndex(), 2)
        start = screen(m.icon)
        QTest.mousePress(m, Qt.LeftButton, pos=start)
        x, y = w.pipe.opt["target"]
        self.assertAlmostEqual(x, 0.4, delta=0.03)
        self.assertAlmostEqual(y, 0, delta=0.03)
        end = start - QPoint(round(144 * scale), 0)
        QTest.mouseMove(m, end)
        wait_for(lambda: w.zone.text().startswith("B2"))
        self.assertAlmostEqual(w.frame.meta["xy"][0], x - 1, delta=0.03)
        QTest.mouseMove(m, start)
        QTest.mouseRelease(m, Qt.LeftButton, pos=start)
        QTest.mouseMove(m, end)
        wait_for(lambda: w.zone.text().startswith("B3"))
        self.assertAlmostEqual(w.pipe.opt["target"][0], x, delta=0.01)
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
            self.assertFalse(w.map.isVisible())
            self.assertIsNone(w.frame.result)
            self.assertFalse(w.frame.meta)
            self.assertEqual(w.counts[-1][0].text(), "—")
            w.complexity.setCurrentIndex(0)
            w.change_complexity(0)
            wait_for(lambda: w.frame is not None)
            self.assertIn("truth", w.frame.meta)
            self.assertEqual(w.pipe.opt["complexity"], 0)
            self.assertTrue(w.map.isVisible())
