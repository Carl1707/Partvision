"""Per-frame coordinates in the original image, shared by both camera views."""

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from partvision.gui.runtime import MONO_FONT
from partvision.gui.widgets import COLORS, box_center
from vision.detector import NAMES

# Qt requests several roles per cell on every repaint.
DISPLAY = Qt.ItemDataRole.DisplayRole.value
ALIGNMENT = Qt.ItemDataRole.TextAlignmentRole.value
FONT = Qt.ItemDataRole.FontRole.value
FOREGROUND = Qt.ItemDataRole.ForegroundRole.value
CLASS_COLORS = [QColor(c) for c in COLORS]
INDEX_COLOR = QColor("#91a6bb")
VALUE_COLOR = QColor("#e3edf6")


class Centers(QAbstractTableModel):
    def __init__(self, parent):
        super().__init__(parent)
        self.rows = []
        self.numbers = QFont(MONO_FONT)
        self.numbers.setPixelSize(13)

    def rowCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else len(self.rows)

    def columnCount(self, parent=None):
        return 0 if parent is not None and parent.isValid() else 4

    def headerData(self, section, orientation, role):
        if role == DISPLAY and orientation == Qt.Horizontal:
            return ("编号", "类别", "X", "Y")[section]

    def data(self, index, role):
        if not index.isValid():
            return None
        if role == ALIGNMENT:
            return Qt.AlignmentFlag.AlignCenter
        if role == FONT:
            return self.numbers if index.column() != 1 else None
        if role == FOREGROUND:
            if index.column() == 1:
                return CLASS_COLORS[self.rows[index.row()][0]]
            return INDEX_COLOR if index.column() == 0 else VALUE_COLOR
        if role == DISPLAY:
            row, col = index.row(), index.column()
            kind, x, y = self.rows[row]
            return (f"{row + 1:02d}", NAMES[kind], x, y)[col]

    def replace(self, boxes):
        rows = [(b.kind, *box_center(b)) for b in boxes]
        if self.rows == rows:
            return
        # Keep the scroll offset when a moving object enters or exits the frame.
        old, new = len(self.rows), len(rows)
        if new > old:
            self.beginInsertRows(QModelIndex(), old, new - 1)
        elif new < old:
            self.beginRemoveRows(QModelIndex(), new, old - 1)
        self.rows = rows
        if new > old:
            self.endInsertRows()
        elif new < old:
            self.endRemoveRows()
        if min(old, new):
            self.dataChanged.emit(self.index(0, 0), self.index(min(old, new) - 1, 3))


class CoordinatePanel(QWidget):
    highlight = Signal(int)

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        top = QHBoxLayout()
        title = QLabel("中心坐标")
        title.setObjectName("title")
        title.setToolTip("原图左上角为原点，X 向右，Y 向下。编号仅对应当前帧。")
        self.source = QLabel()
        self.source.setObjectName("small")
        top.addWidget(title)
        top.addStretch()
        top.addWidget(self.source)
        layout.addLayout(top)
        self.table = table = QTableView()
        table.setObjectName("centers")
        table.setAccessibleName("零件中心坐标（原图像素）")
        self.model = Centers(table)
        table.setModel(self.model)
        table.setShowGrid(False)
        table.setAlternatingRowColors(True)
        table.setSelectionMode(QAbstractItemView.NoSelection)
        table.setFocusPolicy(Qt.NoFocus)
        table.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table.horizontalHeader().setHighlightSections(False)
        table.verticalHeader().hide()
        table.verticalHeader().setDefaultSectionSize(27)
        table.setMinimumHeight(110)
        table.setMouseTracking(True)
        table.entered.connect(lambda index: self.highlight.emit(index.row()))
        table.viewportEntered.connect(lambda: self.highlight.emit(-1))
        table.verticalScrollBar().valueChanged.connect(lambda: self.highlight.emit(-1))
        self.empty = QLabel("暂无目标", table.viewport())
        self.empty.setAlignment(Qt.AlignCenter)
        self.empty.setObjectName("small")
        self.empty.setAttribute(Qt.WA_TransparentForMouseEvents)
        empty_layout = QVBoxLayout(table.viewport())
        empty_layout.addWidget(self.empty)
        layout.addWidget(table, 1)
        self.display(())

    def leaveEvent(self, event):
        self.highlight.emit(-1)
        super().leaveEvent(event)

    def display(self, boxes, truth=False):
        self.source.setText("仿真真值  ·  px" if truth else "识别结果  ·  px")
        self.model.replace(boxes)
        self.empty.setVisible(not boxes)
