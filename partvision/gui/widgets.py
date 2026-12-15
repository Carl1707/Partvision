import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from partvision.gui.runtime import MONO_FONT, UI_FONT
from partvision.simulation.scene_builder import KINDS
from partvision.simulation.trajectory import PATH

COLORS = ["#f6b94d", "#35c5fa", "#38d3a1"]


class View(QWidget):
    drag = Signal(float, float)
    wheel = Signal(int)
    inspect = Signal(str)

    def __init__(self):
        super().__init__()
        self.arr = None
        self.boxes = []
        self.note = "正在载入场景…"
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.rect_img = QRectF()
        self.last = None
        self.paints = 0

    def show_frame(self, img, boxes=(), prefix="", note="等待算法接入"):
        self.arr = img
        self.boxes = boxes
        self.prefix = prefix
        self.note = note
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#080e15"))
        if self.arr is None:
            p.setPen(QColor("#8196a9"))
            p.drawText(self.rect(), Qt.AlignCenter | Qt.TextWordWrap, self.note)
            return
        a = np.ascontiguousarray(self.arr)
        h, w = a.shape[:2]
        if a.ndim == 3:
            a = cv2.cvtColor(a, cv2.COLOR_BGR2BGRA)
        im = QImage(
            a.data,
            w,
            h,
            a.strides[0],
            QImage.Format_RGB32 if a.ndim == 3 else QImage.Format_Grayscale8,
        )
        s = min(self.width() / w, self.height() / h)
        self.rect_img = r = QRectF(
            (self.width() - w * s) / 2, (self.height() - h * s) / 2, w * s, h * s
        )
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        p.drawImage(r, im)
        self.paints += 1
        p.setClipRect(r)
        p.setFont(QFont(UI_FONT, 9))
        for i, b in enumerate(self.boxes):
            x, y, bw, bh = b.xywh
            x = x * s + r.x()
            y = y * s + r.y()
            bw *= s
            bh *= s
            color = QColor(COLORS[b.kind])
            p.setPen(QPen(color, 2))
            for u, dx in [(x, 1), (x + bw, -1)]:
                for v, dy in [(y, 1), (y + bh, -1)]:
                    p.drawLine(QPointF(u, v), QPointF(u + dx * min(10, bw / 3), v))
                    p.drawLine(QPointF(u, v), QPointF(u, v + dy * min(10, bh / 3)))
            label = self.prefix + KINDS[b.kind]
            rect = QRectF(
                x,
                max(r.top(), y - 19),
                p.fontMetrics().horizontalAdvance(label) + 10,
                18,
            )
            p.fillRect(rect, QColor("#df0c1722"))
            p.setPen(color)
            p.drawText(rect, Qt.AlignCenter, label)

    def mousePressEvent(self, e):
        self.last = e.position()
        if self.arr is None or self.rect_img.width() == 0:
            return
        s = self.arr.shape[1] / self.rect_img.width()
        pt = (self.last - self.rect_img.topLeft()) * s
        for b in self.boxes:
            if QRectF(*b.xywh).contains(pt):
                x, y, w, h = b.xywh
                self.inspect.emit(
                    f"{self.prefix}{KINDS[b.kind]}   ·   中心 ({x + w // 2}, {y + h // 2})   ·   {w} × {h} px"
                )
                break

    def mouseMoveEvent(self, e):
        if self.last is None:
            return
        d = e.position() - self.last
        self.last = e.position()
        self.drag.emit(d.x(), d.y())

    def wheelEvent(self, e):
        self.wheel.emit(e.angleDelta().y() // 120)


class Map(QWidget):
    target = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.meta = {}
        self.setMinimumHeight(115)
        self.setCursor(Qt.PointingHandCursor)

    def mousePressEvent(self, e):
        self.target.emit(
            3.2 * e.position().x() / self.width() - 1.6,
            1.2 - 2.4 * e.position().y() / self.height(),
        )

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width() / 4, self.height() / 3
        p.setFont(QFont(MONO_FONT, 9))
        for i in range(4):
            for j in range(3):
                c = QColor(["#647487", "#485d71", "#775945", "#283340"][i]).lighter(
                    120 - 20 * j
                )
                r = QRectF(w * i + 1, h * j + 1, w - 2, h - 2)
                p.setBrush(c)
                p.setPen(Qt.NoPen)
                p.drawRoundedRect(r, 4, 4)
                p.setPen(QColor("#cedae6"))
                p.drawText(
                    r.adjusted(6, 3, 0, 0),
                    Qt.AlignLeft | Qt.AlignTop,
                    "ABC"[j] + str(i + 1),
                )
        if not self.meta:
            return

        def pt(q):
            return QPointF((q[0] + 1.6) * w / 0.8, (1.2 - q[1]) * h / 0.8)

        p.setPen(QPen(QColor("#9eb4bd"), 1, Qt.DashLine))
        p.setBrush(Qt.NoBrush)
        p.drawPolyline(QPolygonF([pt(q) for q in PATH[::6]]))
        p.setPen(QPen(QColor("#65ffde"), 2))
        p.setBrush(QColor("#504aead1"))
        p.drawPolygon(QPolygonF([pt(q) for q in self.meta["quad"]]))
        p.setBrush(QColor("white"))
        p.drawEllipse(pt(self.meta["xy"]), 3, 3)


class Chart(QWidget):
    def __init__(self):
        super().__init__()
        self.samples = []
        self.setMinimumHeight(100)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        h = self.height() - 20
        w = self.width() - 78
        top = max(20, max(self.samples, default=0) * 1.05)
        for v in [0, 8, 16.67]:
            y = int(h * (1 - v / top)) + 8
            p.setPen(QColor("#334155"))
            p.drawLine(0, y, w, y)
            p.setPen(QColor("#a3b2bf"))
            p.drawText(w + 6, y + 4, f"{v:g} ms")
        p.setPen(QPen(QColor("#49debd"), 2))
        p.drawPolyline(
            QPolygonF(
                [
                    QPointF(i * w / 179, h * (1 - v / top) + 8)
                    for i, v in enumerate(self.samples[-180:])
                ]
            )
        )
