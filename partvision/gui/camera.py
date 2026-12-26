"""Minimal live camera page. Only detector output is displayed."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from partvision.gui.coordinates import CoordinatePanel
from partvision.gui.runtime import MONO_FONT
from partvision.gui.widgets import COLORS, View
from partvision.simulation.scene_builder import KINDS


class CameraPage(QWidget):
    tap = Signal(float, float)

    def __init__(self, selector, split):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(18, 18, 18, 18)
        row.setSpacing(16)
        self.view = View()
        row.addWidget(self.view, 1)
        side = QFrame()
        side.setObjectName("panel")
        side.setFixedWidth(290)
        row.addWidget(side)
        col = QVBoxLayout(side)
        col.setContentsMargins(20, 22, 20, 22)
        col.addWidget(selector)
        col.addWidget(split)
        col.addSpacing(12)
        head = QLabel("当前画面")
        head.setObjectName("title")
        col.addWidget(head)
        self.state = QLabel()
        self.state.setObjectName("small")
        col.addWidget(self.state)
        self.hint = QLabel()
        self.hint.setObjectName("small")
        self.hint.setWordWrap(True)
        col.addWidget(self.hint)
        self.view.click.connect(self.tap.emit)
        self.values = []
        for name, color in zip((*KINDS, "合计"), (*COLORS, "#e3eaf2")):
            col.addSpacing(4)
            line = QHBoxLayout()
            title = QLabel(name)
            title.setStyleSheet(f"font-size:17px;color:{color}")
            value = QLabel()
            value.setStyleSheet(f"font: bold 23px '{MONO_FONT}'")
            value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.values.append(value)
            line.addWidget(title)
            line.addWidget(value, 1)
            col.addLayout(line)
        col.addSpacing(16)
        self.positions = CoordinatePanel()
        self.positions.highlight.connect(self.view.highlight_row)
        col.addWidget(self.positions, 1)
        self.clear()

    def clear(self, error=None):
        self.positions.display(())
        self.view.show_frame(None, note=error or "正在连接摄像头…")
        self.state.setText("设备不可用" if error else "等待画面")
        for value in self.values:
            value.setText("—")

    def set_hint(self, text):
        self.hint.setText(text)

    def display(self, frame):
        result = frame.result
        boxes = result.boxes if result else ()
        self.view.show_frame(frame.image, boxes)
        self.positions.display(boxes)
        self.state.setText("算法未接入" if result is None else "实时计数")
        if result is None:
            for value in self.values:
                value.setText("—")
            return
        counts = [0, 0, 0]
        for box in result.boxes:
            counts[box.kind] += 1
        for value, n in zip(self.values, (*counts, len(result.boxes))):
            value.setText(str(n))
