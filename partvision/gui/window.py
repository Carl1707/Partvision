import csv
import time
from collections import deque
from queue import Empty

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from partvision.evaluation.metrics import summary
from partvision.gui.camera import CameraPage
from partvision.gui.runtime import stylesheet
from partvision.gui.widgets import COLORS, Chart, Map, View
from partvision.image_io import write_image
from partvision.settings import DEFAULT, ROOT
from partvision.simulation.scene_builder import KINDS, LIGHTS, SURFACES
from partvision.simulation.table import LEVELS
from partvision.simulation.table import zone as table_zone
from partvision.sources.pipeline import Pipeline
from vision.detector import Settings


def label(t, name=""):
    a = QLabel(t)
    a.setObjectName(name)
    return a


def button(t, fn, name=""):
    a = QPushButton(t)
    a.setObjectName(name)
    a.clicked.connect(fn)
    a.setFocusPolicy(Qt.NoFocus)
    return a


def layout(vertical=False):
    a = QVBoxLayout() if vertical else QHBoxLayout()
    a.setSpacing(10)
    a.setContentsMargins(0, 0, 0, 0)
    return a


def panel():
    a = QFrame()
    a.setObjectName("panel")
    b = layout(True)
    b.setContentsMargins(16, 14, 16, 14)
    a.setLayout(b)
    return a, b


def items(box, *args):
    for arg in args:
        if isinstance(arg, int):
            box.addStretch(arg)
        elif isinstance(arg, QWidget):
            box.addWidget(arg)
        else:
            box.addLayout(arg)


SOURCES = ("sim", "camera", "image", "video")


class Window(QMainWindow):
    def split_button(self):
        toggle = button("分离轻微粘连", self.change_split)
        toggle.setCheckable(True)
        toggle.setChecked(self.opt["split"])
        toggle.setToolTip("尝试分开边缘相接的两个零件，分别识别和计数。")
        return toggle

    def change_split(self, enabled):
        self.opt["split"] = enabled
        self.split.setChecked(enabled)
        self.camera_split.setChecked(enabled)
        self.pipe.set_split(enabled, self.frame)
        self.last_panel = self.last_stage = 0

    def selector(self):
        combo = QComboBox()
        combo.addItems(["MuJoCo  仿真", "手机摄像头", "本地图片", "本地视频"])
        combo.setAccessibleName("视觉来源")
        combo.setToolTip("切换视觉来源：MuJoCo 仿真 / 手机摄像头 / 本地图片 / 本地视频")
        combo.activated.connect(self.choose)
        return combo

    def __init__(self, camera_index=None, kind=None, overrides=None):
        super().__init__()
        self.setWindowTitle("PartVision   /   工业零件视觉实验台")
        # Qt reports logical pixels. On a scaled laptop desktop the available
        # height may be smaller than the workbench, even at 1080p.
        available = self.screen().availableGeometry()
        self.resize(
            min(1260, available.width() - 32), min(800, available.height() - 64)
        )
        self.setStyleSheet(stylesheet())
        self.opt = dict(DEFAULT, split=Settings.split)
        if overrides:
            self.opt.update(overrides)
        self.pipe = None
        self.frame = None
        self.keys = set()
        center = QWidget()
        center.setObjectName("workbench")
        self.screens = QStackedWidget()
        self.setCentralWidget(self.screens)
        center.setMinimumSize(1080, 740)
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setWidget(center)
        self.screens.addWidget(scroll)
        self.camera_source = self.selector()
        self.camera_split = self.split_button()
        self.camera_page = CameraPage(self.camera_source, self.camera_split)
        self.camera_page.tap.connect(self.tap_phone)
        self.screens.addWidget(self.camera_page)
        outer = layout(True)
        outer.setContentsMargins(20, 14, 20, 14)
        center.setLayout(outer)
        top = layout()
        outer.addLayout(top)
        mark = label("◈")
        mark.setStyleSheet("font-size:32px;color:#52e6c0")
        items(top, mark, label("PartVision", "logo"), 1)
        self.pages = QStackedWidget()
        group = QButtonGroup(self)
        for i, t in enumerate(["实时巡检", "算法分析", "实验评价"]):
            b = button(t, lambda checked=False, k=i: self.page(k), "nav")
            b.setCheckable(True)
            group.addButton(b)
            top.addWidget(b)
            b.setChecked(i == 0)
        self.fps = label("— FPS", "live")
        items(
            top,
            1,
            self.fps,
            button("保存原图", self.save),
            button("全屏  F11", self.full),
        )
        body = layout()
        outer.addLayout(body, 1)
        left = layout(True)
        body.addLayout(left, 1)
        screen, box = panel()
        left.addWidget(screen, 1)
        self.source = self.selector()
        self.info = label("启动中", "small")
        self.split = self.split_button()
        self.overlay = button("显示真值框", self.refresh)
        self.overlay.setCheckable(True)
        self.pause = button("暂停", self.toggle)
        bar = layout()
        items(bar, self.source, self.info, 1, self.split, self.overlay, self.pause)
        box.addLayout(bar)
        box.addWidget(self.pages, 1)
        self.view = View()
        live = QWidget()
        pair = layout()
        live.setLayout(pair)
        self.map = Map()
        self.map.target.connect(self.locate)
        pair.addWidget(self.map, 4)
        pair.addWidget(self.view, 6)
        self.pages.addWidget(live)
        self.view.drag.connect(self.pan)
        self.view.wheel.connect(self.zoom)
        self.view.inspect.connect(self.statusBarMessage)
        self.stages = []
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        stage = QWidget()
        stage.setLayout(grid)
        self.pages.addWidget(stage)
        for i, t in enumerate(
            ["原图", "光照校正", "滤波", "二值化", "粘连分离", "检测结果"]
        ):
            a = layout(True)
            v = View()
            a.addWidget(label(t, "small"))
            a.addWidget(v, 1)
            grid.addLayout(a, i // 3, i % 3)
            self.stages.append(v)
        self.evaluation()
        self.caption = label("", "small")
        self.coords = label("", "small")
        line = layout()
        items(line, self.caption, 1, self.coords)
        box.addLayout(line)
        self.controls(left)
        side = layout(True)
        body.addLayout(side)
        self.sidebar(side)
        self.status = label("", "small")
        self.device = label("", "small")
        foot = layout()
        items(foot, self.status, 1, self.device)
        outer.addLayout(foot)
        self.message_until = 0
        for key, fn in [
            ("F11", self.full),
            ("Space", self.toggle),
            ("Esc", self.showNormal),
        ]:
            QShortcut(QKeySequence(key), self, activated=fn)
        self.camera_index = 0 if camera_index is None else camera_index
        if kind:
            self.start(kind, camera_index if camera_index is not None else 0)
        else:
            self.start("sim" if camera_index is None else "camera", camera_index)
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.timer.start(4)

    def evaluation(self):
        page = QWidget()
        a = layout(True)
        page.setLayout(a)
        self.pages.addWidget(page)
        self.evalnote = label("", "small")
        line = layout()
        items(line, label("仿真评测", "title"), 1, button("导出 CSV", self.export))
        items(a, line, self.evalnote)
        row = layout()
        self.metrics = []
        for name in ["精确率", "召回率", "F1", "分类计数 MAE"]:
            card, b = panel()
            val = label("—", "value")
            items(b, label(name, "small"), val)
            self.metrics.append(val)
            row.addWidget(card)
        a.addLayout(row)
        a.addWidget(label("最近 180 帧采集耗时  /  ms", "title"))
        self.chart = Chart()
        a.addWidget(self.chart, 1)
        a.addWidget(
            label(
                "按类别匹配，IoU ≥ 0.5   ·   指标基于最近 3600 个已显示帧   ·   CSV 包含分区与逐帧数据",
                "small",
            )
        )

    def controls(self, left):
        self.ctrl, a = panel()
        left.addWidget(self.ctrl)
        line = layout()
        self.mode = QComboBox()
        self.mode.addItems(["自动巡航", "手动移动", "定点观察", "压力测试"])
        self.mode.setToolTip(
            "压力测试保持零件布局不变，以两倍速度巡航，倾角在 ±25° 间摆动，并加入水平模糊、亮度波动和噪声。"
        )
        self.mode.currentIndexChanged.connect(self.change_mode)
        self.seed = label("", "small")
        items(
            line,
            self.mode,
            label("WASD 移动   ·   拖动画面   ·   滚轮调高", "small"),
            1,
            self.seed,
            button("重置", self.reset),
            button("随机布置", self.shuffle, "action"),
        )
        a.addLayout(line)
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        a.addLayout(grid)
        self.sliders = {}
        for i, (k, t, lo, hi, mult, unit) in enumerate(
            [
                ("speed", "速度", 3, 60, 100, " cm/s"),
                ("height_m", "高度", 20, 48, 100, " cm"),
                ("tilt_deg", "倾角", -25, 25, 1, "°"),
                ("gain", "曝光", 40, 155, 100, "%"),
            ]
        ):
            sl = QSlider(Qt.Horizontal)
            sl.setRange(lo, hi)
            val = label("", "small")
            val.setMinimumWidth(64)

            def update(v, key=k, m=mult, suffix=unit, out=val):
                self.opt[key] = v / m
                out.setText(str(v) + suffix)
                if self.pipe:
                    self.pipe.opt[key] = v / m

            sl.valueChanged.connect(update)
            sl.setValue(round(self.opt[k] * mult))
            self.sliders[k] = (sl, mult)
            for j, widget in enumerate([label(t, "small"), sl, val]):
                grid.addWidget(widget, i // 2, 3 * (i % 2) + j)

    def sidebar(self, side):
        card, a = panel()
        card.setFixedWidth(315)
        side.addWidget(card)
        row = layout()
        self.det = label("算法未接入", "small")
        items(row, label("视野计数", "title"), 1, self.det)
        a.addLayout(row)
        grid = QGridLayout()
        grid.setVerticalSpacing(9)
        grid.setColumnStretch(0, 1)
        for j, t in enumerate(["零件类别", "仿真真值", "识别结果"]):
            grid.addWidget(label(t, "small"), 0, j)
        self.counts = []
        for i, t in enumerate([*KINDS, "合计"]):
            text = label(
                t if i == 3 else f'<span style="color:{COLORS[i]}">●</span>　{t}'
            )
            grid.addWidget(text, i + 1, 0)
            vals = []
            for j in range(2):
                v = label("—", "value")
                v.setAlignment(Qt.AlignCenter)
                grid.addWidget(v, i + 1, j + 1)
                vals.append(v)
            self.counts.append(vals)
        a.addLayout(grid)
        card, a = panel()
        side.addWidget(card, 1)
        line = layout()
        items(line, label("工作台", "title"), 1, label("点击定位 · 拖动相机", "small"))
        a.addLayout(line)
        self.complexity = QComboBox()
        self.complexity.setAccessibleName("场景复杂度")
        self.complexity.addItems(LEVELS)
        self.complexity.setCurrentIndex(self.opt["complexity"])
        self.complexity.activated.connect(self.change_complexity)
        a.addWidget(self.complexity)
        a.addWidget(label("左侧飞行姿态  /  右侧相机画面", "small"))
        self.zone = label("—")
        a.addWidget(self.zone)
        a.addWidget(label("A 强光   /   B 常光   /   C 弱光", "small"))
        card, a = panel()
        side.addWidget(card)
        items(a, label("运行状态", "title"))
        self.perf = []
        for t in [
            "采集与真值投影",
            "识别耗时",
            "采集至界面提交",
            "丢帧   处理前 / 显示前",
        ]:
            line = layout()
            v = label("—")
            items(line, label(t, "small"), 1, v)
            a.addLayout(line)
            self.perf.append(v)

    def start(self, kind, path=None):
        if self.pipe:
            self.pipe.close()
        camera = kind == "camera"
        if camera:
            self.camera_index = path
        self.camera_source.setItemText(1, "手机摄像头")
        self.camera_page.clear()
        self.camera_page.set_hint(self.phone_hint(kind))
        self.screens.setCurrentIndex(int(camera))
        self.det.setText("算法未接入")
        self.frame = None
        self.keys.clear()
        self.opt.update(move=(0, 0), target=None)
        self.history = deque(maxlen=3600)
        self.times = deque(maxlen=100)
        self.last_panel = 0
        self.last_stage = 0
        self.last_rate = time.perf_counter()
        self.rate_count = 0
        self.pipe = Pipeline(kind, path, self.opt)
        self.sync_sources()
        self.ctrl.setEnabled(kind == "sim")
        self.map.setVisible(kind == "sim")
        self.complexity.setEnabled(kind == "sim")
        self.overlay.setEnabled(kind == "sim")
        self.pause.setEnabled(kind != "image")
        self.pause.setText("暂停")
        self.seed.setText(f"种子 {self.opt['seed']}")
        self.message_until = 0
        self.status.setText("载入中…")
        self.device.clear()
        self.caption.clear()
        self.coords.clear()
        self.info.clear()
        self.fps.setText("— FPS")
        self.zone.setText("—")
        self.map.show_overview(None)
        self.view.show_frame(None, note="正在载入…")
        for s in self.stages:
            s.show_frame(None)
        for pair in self.counts:
            for val in pair:
                val.setText("—")
        for v in self.perf + self.metrics:
            v.setText("—")
        self.chart.samples = []
        self.chart.update()
        self.evalnote.setText("等待数据")

    def sync_sources(self):
        for selector in (self.source, self.camera_source):
            selector.setCurrentIndex(SOURCES.index(self.pipe.kind))

    def phone_hint(self, kind):
        if kind != "camera":
            return ""
        if str(self.opt.get("phone_mode", "camera")).lower() == "screen":
            return "点击画面对焦 · 手机相机 App 镜像"
        return "连续自动对焦 · 手机摄像头"

    def tap_phone(self, fx, fy):
        if not self.pipe or self.pipe.kind != "camera":
            return
        if self.pipe.tap(fx, fy):
            self.camera_page.set_hint("已发送对焦点击")
            QTimer.singleShot(
                1200,
                lambda: self.camera_page.set_hint(self.phone_hint("camera"))
                if self.pipe and self.pipe.kind == "camera"
                else None,
            )

    def choose(self, index):
        kind = SOURCES[index]
        path = None
        if kind == "camera":
            path = 0
        elif kind in ("image", "video"):
            path = QFileDialog.getOpenFileName(
                self,
                "打开文件",
                "",
                (
                    "图片 (*.jpg *.jpeg *.png *.bmp *.tif *.webp)"
                    if kind == "image"
                    else "视频 (*.mp4 *.avi *.mkv *.mov *.webm)"
                )
                + ";;全部文件 (*)",
            )[0]
            if not path:
                kind = None
        if kind:
            self.start(kind, path)
        else:
            self.sync_sources()

    def page(self, k):
        self.pages.setCurrentIndex(k)
        self.refresh()

    def refresh(self):
        self.last_panel = self.last_stage = 0
        if self.frame is not None:
            self.draw(time.perf_counter())

    def toggle(self):
        if self.pipe.kind in ("image", "camera"):
            return
        self.pipe.paused = not self.pipe.paused
        if self.pipe.paused and self.frame is not None:
            if self.frame.split != self.opt["split"]:
                self.pipe.set_split(self.opt["split"], self.frame)
            else:
                self.refresh()
        self.pause.setText("继续" if self.pipe.paused else "暂停")
        self.fps.setText("PAUSED" if self.pipe.paused else "— FPS")
        self.last_rate = time.perf_counter()
        self.rate_count = 0

    def full(self):
        self.showNormal() if self.isFullScreen() else self.showFullScreen()

    def reset(self):
        for k, (s, m) in self.sliders.items():
            s.setValue(round(DEFAULT[k] * m))
        self.mode.setCurrentIndex(0)
        self.complexity.setCurrentIndex(DEFAULT["complexity"])
        self.change_complexity(DEFAULT["complexity"])

    def change_complexity(self, index):
        self.opt["complexity"] = index
        self.start("sim")

    def shuffle(self):
        self.opt["seed"] += 1
        self.start("sim")

    def change_mode(self, i):
        self.opt["mode"] = i
        self.pipe.opt.update(mode=i, target=None)
        self.sliders["tilt_deg"][0].setEnabled(i != 3)
        self.sliders["speed"][0].setEnabled(i != 2)

    def locate(self, x, y):
        if self.pipe.kind != "sim":
            return
        self.mode.setCurrentIndex(2)
        self.pipe.opt["target"] = (x, y)
        if self.pipe.paused:
            self.toggle()

    def pan(self, x, y):
        if not self.frame or not self.frame.meta:
            return
        q = self.frame.meta["quad"]
        s = (q[1, 0] - q[0, 0]) / max(1, self.view.rect_img.width())
        a, b = (
            self.pipe.opt["target"]
            if self.pipe.opt["target"] is not None
            else self.frame.meta["xy"]
        )
        self.locate(a - s * x, b + s * y)

    def zoom(self, d):
        if self.pipe.kind == "sim":
            sl = self.sliders["height_m"][0]
            sl.setValue(sl.value() - d)

    def movement(self):
        k = self.keys
        self.pipe.opt["move"] = (
            int("D" in k) - int("A" in k),
            int("W" in k) - int("S" in k),
        )

    def keyPressEvent(self, e):
        if e.key() in map(ord, "WASD") and self.pipe.kind == "sim":
            if self.mode.currentIndex() != 1:
                self.mode.setCurrentIndex(1)
            self.keys.add(chr(e.key()))
            self.movement()
        else:
            super().keyPressEvent(e)

    def keyReleaseEvent(self, e):
        if not e.isAutoRepeat() and e.key() in map(ord, "WASD"):
            self.keys.discard(chr(e.key()))
            self.movement()
        else:
            super().keyReleaseEvent(e)

    def statusBarMessage(self, text):
        self.message_until = time.perf_counter() + 4
        self.status.setText(text)

    def save(self):
        if not self.frame:
            return
        dest = ROOT / "results"
        path = dest / f"frame_{time.time_ns()}.png"
        try:
            dest.mkdir(exist_ok=True)
            write_image(path, self.frame.image)
        except (OSError, cv2.error):
            self.statusBarMessage("图片写入失败")
        else:
            self.statusBarMessage(f"已保存 results/{path.name}")

    def export(self):
        path = QFileDialog.getSaveFileName(
            self, "导出实验记录", "partvision.csv", "CSV (*.csv)"
        )[0]
        if path:
            with open(path, "w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "frame",
                        "zone",
                        "source_ms",
                        "vision_ms",
                        "submit_ms",
                        "TP",
                        "FP",
                        "FN",
                        "MAE",
                        "seed",
                        "complexity",
                        "truth_coin",
                        "truth_nut",
                        "truth_screw",
                        "pred_coin",
                        "pred_nut",
                        "pred_screw",
                        "split",
                    ]
                )
                writer.writerows(self.history)
            self.statusBarMessage("CSV 已导出")

    def tick(self):
        if self.pipe.error:
            err = self.pipe.error
            self.pipe.error = ""
            if self.pipe.kind == "camera":
                self.frame = None
                self.camera_page.clear(err)
                return
            self.view.show_frame(None, note="输入不可用，请重新选择")
            self.status.setText("输入错误")
            QMessageBox.warning(self, "输入异常", err)
            return
        if self.pipe.done.is_set():
            return
        try:
            f = self.pipe.ready.get_nowait()
        except Empty:
            return
        if self.frame is not None:
            if f.id < self.frame.id or (self.pipe.paused and f.id != self.frame.id):
                return
        if f.split != self.opt["split"]:
            if self.frame is None:
                self.pipe.set_split(self.opt["split"], f)
            return
        self.frame = f
        if self.pipe.kind == "camera":
            self.camera_page.display(f)
            return
        now = time.perf_counter()
        if not self.pipe.paused:
            self.rate_count += 1
        if now - self.last_rate >= 1 and not self.pipe.paused:
            self.fps.setText(f"{self.rate_count / (now - self.last_rate):.1f} FPS")
            self.last_rate = now
            self.rate_count = 0
        self.draw(now, True)

    def draw(self, now, new=False):
        f = self.frame
        meta = f.meta
        r = f.result
        truth = meta.get("truth")
        is_sim = truth is not None
        gt = is_sim and self.overlay.isChecked()
        page = self.pages.currentIndex()
        if page == 0:
            if is_sim:
                self.map.show_overview(meta)
            self.view.show_frame(
                f.image, truth if gt else (r.boxes if r else []), "GT " if gt else ""
            )
        if page == 1 and now - self.last_stage > 0.05:
            self.last_stage = now
            self.stages[0].show_frame(f.image)
            for i, k in enumerate(["corrected", "filtered", "binary", "separated"]):
                self.stages[i + 1].show_frame(r.stages.get(k) if r else None)
            self.stages[-1].show_frame(f.image if r else None, r.boxes if r else [])
        zone = ""
        title = "外部输入"
        if is_sim:
            x, y = meta["xy"]
            i, j = table_zone(x, y)
            zone = "ABC"[j] + str(i + 1)
            title = f"{zone}   ·   {SURFACES[i]}   /   {LIGHTS[j]}"

        def count(boxes):
            return (
                [sum(b.kind == i for b in boxes) for i in range(3)]
                if boxes is not None
                else [None] * 3
            )

        t = count(truth)
        p = count(r.boxes if r else None)
        if new:
            latency = (time.perf_counter() - f.start) * 1000
            if self.history and self.history[-1][0] == f.id:
                # Replace the original measurement, excluding time spent paused.
                latency = self.history.pop()[4]
                self.times.pop()
                self.last_panel = self.last_stage = 0
            self.history.append(
                [
                    f.id,
                    zone,
                    f.read_ms,
                    f.detect_ms if r else None,
                    latency,
                    *(f.metrics or [None] * 4),
                    self.opt["seed"] if is_sim else None,
                    self.opt["complexity"] if is_sim else None,
                    *t,
                    *p,
                    f.split,
                ]
            )
            self.times.append([f.read_ms, f.detect_ms, latency])
        if now - self.last_panel < 0.095 and not self.pipe.paused:
            return
        self.last_panel = now
        self.det.setText("已接入" if r else "算法未接入")
        for vals, boxes, col in [(t, truth, 0), (p, r.boxes if r else None, 1)]:
            for pair, n in zip(
                self.counts, vals + [len(boxes) if boxes is not None else None]
            ):
                pair[col].setText(str(n) if n is not None else "—")

        self.zone.setText(title)
        self.info.setText(f"{f.image.shape[1]} × {f.image.shape[0]}   /   #{f.id:06d}")
        self.device.setText(meta.get("device", "OpenCV"))
        self.caption.setText(
            ("GT  仿真真值框" if gt and page == 0 else "RGB  原始输入")
            if not r
            else "检测器在线"
        )
        if is_sim:
            self.coords.setText(
                f"中心 ({x:+.2f}, {y:+.2f}) m    高度 {meta['height'] * 100:.1f} cm    倾角 {meta['angle']:+.1f}°"
            )
        if now >= self.message_until:
            self.status.setText(
                "真值要求入镜 ≥ 70% 且遮挡 < 50%   ·   点击真值框查看坐标"
                if is_sim
                else "外部图像源   ·   无仿真真值"
            )
        avg = np.mean(self.times, axis=0)
        for i in range(3):
            self.perf[i].setText("—" if i == 1 and not r else f"{avg[i]:.2f} ms")
        self.perf[3].setText(" / ".join(map(str, self.pipe.drops)))
        if page == 2:
            rows = [v[5:9] for v in self.history if v[5] is not None]
            self.evalnote.setText(
                f"有效评测帧  {len(rows)}"
                if rows
                else "评测需要仿真真值与识别结果。当前仅记录采集性能。"
            )
            for w, v in zip(self.metrics, summary(rows)):
                w.setText(v)
            self.chart.samples = [v[2] for v in self.history]
            self.chart.update()

    def closeEvent(self, e):
        self.timer.stop()
        self.pipe.close()
        super().closeEvent(e)
