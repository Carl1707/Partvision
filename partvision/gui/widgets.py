import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from partvision.gui.runtime import UI_FONT
from partvision.simulation.flight import (
    camera_icon,
    map_background,
    overview,
    project,
    unproject,
)
from partvision.simulation.scene_builder import KINDS

COLORS = ["#f6b94d", "#35c5fa", "#38d3a1"]


def box_center(box):
    x, y, w, h = box.xywh
    return x + w // 2, y + h // 2


class View(QWidget):
    drag = Signal(float, float)
    wheel = Signal(int)
    inspect = Signal(str)
    click = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.arr = None
        self.boxes = []
        self.note = "正在载入场景…"
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.rect_img = QRectF()
        self.last = None
        self.paints = 0
        self.active_row = -1

    def highlight_row(self, row):
        self.active_row = row
        self.update()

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
            center = r.topLeft() + QPointF(*box_center(b)) * s
            p.setPen(QPen(QColor("#0a131d"), 1))
            p.setBrush(color)
            p.drawEllipse(center, 2.5, 2.5)
            p.setBrush(Qt.NoBrush)
            active = self.active_row == i
            if active:
                p.setPen(QPen(color, 2))
                p.drawRect(QRectF(x - 2, y - 2, bw + 4, bh + 4))
            label = f"{i + 1:02d}"
            if s >= 0.52 or active:
                label += " " + KINDS[b.kind]
            width = p.fontMetrics().horizontalAdvance(label) + 8
            rect = QRectF(min(x, r.right() - width), max(r.top(), y - 18), width, 17)
            p.fillRect(rect, color if active else QColor("#ed0c1722"))
            p.setPen(QColor("#0b1017") if active else color)
            p.drawText(rect, Qt.AlignCenter, label)

    def mousePressEvent(self, e):
        self.last = e.position()
        if self.arr is None or self.rect_img.width() == 0:
            return
        if self.rect_img.contains(self.last):
            self.click.emit(
                (self.last.x() - self.rect_img.x()) / self.rect_img.width(),
                (self.last.y() - self.rect_img.y()) / self.rect_img.height(),
            )
        s = self.arr.shape[1] / self.rect_img.width()
        pt = (self.last - self.rect_img.topLeft()) * s
        for number, b in enumerate(self.boxes, 1):
            if QRectF(*b.xywh).contains(pt):
                _, _, w, h = b.xywh
                self.inspect.emit(
                    f"{self.prefix}{number:02d} {KINDS[b.kind]}   ·   中心 {box_center(b)}   ·   {w} × {h} px"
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


class Map(View):
    target = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.offset = None
        self.setMouseTracking(True)
        self.background = None
        self.centers = self.path = None
        self.setCursor(Qt.PointingHandCursor)

    def show_overview(self, meta):
        if meta is None:
            self.end_drag()
            self.background = self.centers = self.path = None
            self.show_frame(None, note="正在载入飞行姿态…")
            return
        tip, rot = camera_icon(meta)
        self.icon = QPointF(*(tip + rot @ (0, -23)))
        self.ground = QPointF(*project(meta["xy"]))
        if (
            self.background is None
            or self.centers is not meta.get("centers")
            or self.path is not meta.get("path")
        ):
            self.centers, self.path = meta.get("centers"), meta.get("path")
            self.background = map_background(meta)
        self.show_frame(overview(meta, self.background))

    def image_point(self, pos):
        scale = self.arr.shape[1] / self.rect_img.width()
        return (pos - self.rect_img.topLeft()) * scale

    def on_camera(self, pt):
        # Keep the small camera easy to grab even on a narrow map.
        radius = max(33, 10 * self.arr.shape[1] / self.rect_img.width())
        delta = pt - self.icon
        return QPointF.dotProduct(delta, delta) <= radius * radius

    def mousePressEvent(self, e):
        if (
            e.button() != Qt.LeftButton
            or self.arr is None
            or not self.rect_img.contains(e.position())
        ):
            return
        pt = self.image_point(e.position())
        # The raised icon and its ground target have different map coordinates.
        self.offset = pt - self.ground if self.on_camera(pt) else QPointF()
        anchor = pt - self.offset
        target = unproject(anchor.x(), anchor.y())
        if target is None:
            self.end_drag()
            return
        self.setCursor(Qt.ClosedHandCursor)
        self.target.emit(*target)

    def mouseMoveEvent(self, e):
        if self.arr is None or self.rect_img.isEmpty():
            return
        pt = self.image_point(e.position())
        if self.offset is not None and e.buttons() & Qt.LeftButton:
            anchor = pt - self.offset
            self.target.emit(*unproject(anchor.x(), anchor.y(), clamp=True))
        else:
            self.setCursor(
                Qt.OpenHandCursor if self.on_camera(pt) else Qt.PointingHandCursor
            )

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.end_drag()

    def end_drag(self):
        self.offset = None
        self.setCursor(Qt.PointingHandCursor)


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
