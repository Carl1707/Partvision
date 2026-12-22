"""Tk 界面与取帧线程之间只传递同一帧的图像、结果和参数。"""

import time
import tkinter as tk
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from partvision.settings import ROOT
from partvision.simulation.flight import overview
from partvision.simulation.table import LEVELS
from vision.detector import NAMES, Detector, Settings

from . import demo
from .inputs import read_image, simulation_frames, video_frames
from .rendering import COLORS, VIEWS, center, render, save_result

FONT_FAMILY = "SimSun"  # 宋体
DEFAULT_RATE = 24


class App:
    def __init__(self, root):
        self.root = root
        root.title("零件识别  ·  数字图像处理")
        # Tk 字号使用点，其余固定像素尺寸也随系统 DPI 调整。
        self.scale = max(1, round(root.winfo_fpixels("1i") / 96, 2))
        width = min(self.px(1180), round(root.winfo_screenwidth() * 0.95))
        height = min(self.px(720), round(root.winfo_screenheight() * 0.88))
        root.geometry(f"{width}x{height}")
        root.minsize(min(width, self.px(880)), min(height, self.px(570)))
        root.configure(bg="#F3F5F8")
        base_font = (FONT_FAMILY, 10)
        root.option_add("*Font", base_font)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(
            ".",
            font=base_font,
            background="#F3F5F8",
            foreground="#202D3E",
            borderwidth=0,
        )
        style.configure(
            "TButton", background="white", padding=(self.px(12), self.px(7))
        )
        style.map("TButton", background=[("active", "#DDEAF8")])
        style.configure(
            "Treeview",
            rowheight=self.px(30),
            fieldbackground="white",
            background="white",
        )
        style.configure(
            "Treeview.Heading", font=base_font, background="#E6EBF2", padding=5
        )
        self.settings = Settings()
        self.rate = DEFAULT_RATE
        self.stop = Event()
        self.workers = []
        self.paused = Event()
        self.queue = Queue()
        self.live = False
        self.bgr = None
        self.photo = None
        self.image_id = None
        self.flight = None
        self.build()
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.still(demo.frame(), "内置样例")
        root.after(25, self.poll)

    def px(self, value):
        return round(value * self.scale)

    def build(self):
        top = ttk.Frame(self.root)
        top.pack(fill="x", padx=self.px(18), pady=(self.px(15), self.px(12)))
        ttk.Label(top, text="零件识别", font=(FONT_FAMILY, 15, "bold")).pack(
            side="left", padx=(0, 18)
        )
        for title, action in [
            ("图片", self.image),
            ("视频", self.video),
            ("摄像头", self.camera),
        ]:
            ttk.Button(top, text=title, command=action).pack(side="left", padx=3)
        sim = ttk.Menubutton(top, text="虚拟场景")
        menu = tk.Menu(sim, tearoff=False)
        for level, title in enumerate(LEVELS):
            menu.add_command(
                label=f"PartVision · {title}",
                command=lambda i=level: self.start(
                    LEVELS[i], simulation_frames, (ROOT, i)
                ),
            )
        menu.add_command(
            label="内置动态样例",
            command=lambda: self.start("内置动态样例", simulation_frames, None),
        )
        menu.add_command(label="其他 PartVision 目录…", command=self.simulation)
        sim.configure(menu=menu)
        sim.pack(side="left", padx=3)
        ttk.Button(top, text="保存结果", command=self.save).pack(side="right")
        ttk.Button(top, text="参数", command=self.options).pack(side="right", padx=6)

        self.status = tk.StringVar()
        ttk.Label(self.root, textvariable=self.status, foreground="#50627A").pack(
            side="bottom", fill="x", padx=self.px(18), pady=self.px(11)
        )
        body = ttk.Frame(self.root)
        body.pack(fill="both", expand=True, padx=self.px(18))
        panel = ttk.Frame(body, width=self.px(268))
        panel.pack(side="right", fill="y", padx=(self.px(16), 0))
        panel.pack_propagate(False)
        row = ttk.Frame(panel)
        row.pack(fill="x", pady=(3, 9))
        ttk.Label(row, text="当前画面", font=(FONT_FAMILY, 12, "bold")).pack(
            side="left"
        )
        self.total = ttk.Label(row)
        self.total.pack(side="right")
        self.counts = []
        for name, color in zip(NAMES, COLORS):
            line = tk.Frame(panel, bg="white", padx=14, pady=6)
            line.pack(fill="x", pady=2)
            tk.Label(line, text="●  " + name, bg="white", fg=color).pack(side="left")
            count = tk.Label(line, font=(FONT_FAMILY, 15, "bold"), fg=color, bg="white")
            count.pack(side="right")
            self.counts.append(count)
        ttk.Label(panel, text="中心坐标  /  像素", foreground="#50627A").pack(
            anchor="w", pady=(18, 6)
        )
        table = ttk.Frame(panel)
        table.pack(fill="both", expand=True)
        cols = ("编号", "类别", "X", "Y")
        self.table = ttk.Treeview(table, columns=cols, show="headings", height=5)
        for col in cols:
            self.table.heading(col, text=col)
            self.table.column(col, width=self.px(57), anchor="center")
        scroll = ttk.Scrollbar(table, command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.table.pack(fill="both", expand=True)
        tools = ttk.Frame(body)
        tools.pack(fill="x", pady=(0, 9))
        self.view = tk.StringVar(value="识别结果")
        views = ttk.Combobox(
            tools,
            textvariable=self.view,
            values=list(VIEWS),
            width=11,
            state="readonly",
        )
        views.pack(side="left")
        views.bind("<<ComboboxSelected>>", self.redraw)
        self.source = ttk.Label(tools, text="", foreground="#50627A")
        self.source.pack(side="left", padx=12)
        self.end = ttk.Button(tools, text="停止", command=self.finish)
        self.end.pack(side="right")
        self.pause = ttk.Button(tools, text="暂停", command=self.toggle)
        self.pause.pack(side="right", padx=6)
        self.canvas = tk.Canvas(
            body, bg="#1B2430", highlightthickness=0, width=1, height=1
        )
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.redraw)

    def redraw(self, event=None):
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if self.bgr is None or min(w, h) < 5:
            return
        split = int(w * 0.40) if self.flight is not None else 0
        image = render(self.bgr, self.result, self.view.get(), (w - split, h))
        if split:
            left = Image.fromarray(self.flight[:, :, ::-1])
            left.thumbnail((split - 1, h))
            pair = Image.new("RGB", (w, h), "#0B1118")
            pair.paste(left, ((split - left.width) // 2, (h - left.height) // 2))
            pair.paste(
                image, (split + (w - split - image.width) // 2, (h - image.height) // 2)
            )
            image = pair
        # 同一分辨率下复用 Tk 图像和画布对象，减少高分屏逐帧分配。
        if (
            self.photo is None
            or (self.photo.width(), self.photo.height()) != image.size
        ):
            self.photo = ImageTk.PhotoImage(image)
            self.canvas.delete("all")
            self.image_id = self.canvas.create_image(w // 2, h // 2, image=self.photo)
        else:
            self.photo.paste(image)
            self.canvas.coords(self.image_id, w // 2, h // 2)

    def display(self, bgr, result, elapsed):
        self.bgr, self.result = bgr, result
        self.redraw()
        self.table.delete(*self.table.get_children())
        counts = [0, 0, 0]
        for i, box in enumerate(result.boxes, 1):
            counts[box.kind] += 1
            self.table.insert("", "end", values=(i, NAMES[box.kind], *center(box)))
        for label, number in zip(self.counts, counts):
            label.configure(text=str(number))
        self.total.configure(text=f"合计  {sum(counts)}")
        h, w = bgr.shape[:2]
        rate = ""
        if self.live:
            rate = f"   ·   目标 {self.rate} 帧/秒   ·   显示 {self.fps} 帧/秒"
        self.status.set(
            f"{w} × {h}   ·   识别耗时 {elapsed:.1f} ms   ·   光照 {self.settings.exposure}{rate}"
        )

    def refresh(self):
        if self.bgr is not None:
            start = time.perf_counter()
            result = Detector(self.settings).process(self.bgr)
            self.display(self.bgr, result, (time.perf_counter() - start) * 1000)

    def still(self, bgr, name):
        self.finish()
        self.flight = None
        self.source.configure(text=name[:28])
        self.bgr = bgr
        self.refresh()

    def image(self):
        path = filedialog.askopenfilename(
            title="选择图片",
            initialdir=ROOT / "assets" / "samples",
            filetypes=[
                ("图片", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"),
                ("全部文件", "*"),
            ],
        )
        if path:
            try:
                self.still(read_image(path), Path(path).name)
            except Exception as exc:  # noqa: BLE001 - surface input and device errors in the GUI
                messagebox.showerror("图片读取失败", str(exc))

    def video(self):
        path = filedialog.askopenfilename(
            title="选择视频",
            filetypes=[("视频", "*.mp4 *.avi *.mov *.mkv *.wmv"), ("全部文件", "*")],
        )
        if path:
            self.start(Path(path).name, video_frames, path)

    def camera(self):
        from tkinter.simpledialog import askinteger

        index = askinteger(
            "摄像头", "设备编号", initialvalue=0, minvalue=0, parent=self.root
        )
        if index is not None:
            self.start(f"摄像头 {index}", video_frames, index)

    def simulation(self):
        path = filedialog.askdirectory(
            title="选择可信的 PartVision 根目录，将运行该目录的仿真代码"
        )
        if path:
            self.start("PartVision", simulation_frames, (path, 1))

    def start(self, name, factory, arg):
        self.finish()
        self.flight = None
        self.bgr = None
        self.photo = None
        self.canvas.delete("all")
        self.table.delete(*self.table.get_children())
        self.total.configure(text="合计  —")
        for label in self.counts:
            label.configure(text="—")
        self.source.configure(text=name[:28])
        self.status.set("正在连接输入…")
        self.live = True
        self.reset_fps()
        self.pause.configure(state="normal")
        self.end.configure(state="normal")
        self.stop, self.paused, self.queue = Event(), Event(), Queue(maxsize=1)
        frames = factory(arg, lambda: self.rate, self.stop)
        worker = Thread(
            target=self.worker,
            args=(frames, self.stop, self.paused, self.queue),
            daemon=True,
        )
        self.workers = [thread for thread in self.workers if thread.is_alive()]
        self.workers.append(worker)
        worker.start()

    def worker(self, frames, stop, paused, out):
        # 每次切换源都使用独立队列，旧任务不能向新界面写入。
        try:
            for bgr in frames:
                while paused.is_set() or out.full():
                    if stop.wait(0.004):
                        return
                if stop.is_set():
                    return
                flight = None
                if isinstance(bgr, tuple):
                    bgr, meta = bgr
                    if "camera" in meta:
                        flight = overview(meta)
                cfg = self.settings
                start = time.perf_counter()
                result = Detector(cfg).process(bgr)
                out.put(
                    (bgr, result, (time.perf_counter() - start) * 1000, cfg, flight)
                )
            last = "播放结束"
        except Exception as exc:  # noqa: BLE001 - surface input and device errors in the GUI
            last = f"输入失败  ·  {exc}"
        finally:
            frames.close()
        while out.full():
            if stop.wait(0.02):
                return
        out.put(last)

    def reset_fps(self):
        self.fps = "—"
        self.first_frame = None
        self.frame_count = 0

    def count_frame(self):
        now = time.perf_counter()
        if self.first_frame is None:
            self.first_frame = now
            return
        self.frame_count += 1
        interval = now - self.first_frame
        if interval >= 1:
            self.fps = f"{self.frame_count / interval:.1f}"
            self.first_frame = now
            self.frame_count = 0

    def poll(self):
        try:
            if self.live and not self.paused.is_set():
                item = self.queue.get_nowait()
                if isinstance(item, str):
                    self.finish(item)
                else:
                    bgr, result, elapsed, cfg, self.flight = item
                    self.count_frame()
                    if cfg == self.settings:
                        self.display(bgr, result, elapsed)
                    else:
                        self.bgr = bgr
                        self.refresh()
        except Empty:
            pass
        finally:
            self.root.after(
                4 if self.live and not self.paused.is_set() else 40, self.poll
            )

    def toggle(self):
        if self.paused.is_set():
            self.reset_fps()
            self.paused.clear()
            self.pause.configure(text="暂停")
        else:
            self.paused.set()
            self.pause.configure(text="继续")

    def finish(self, message="已停止，保留最后一帧"):
        self.stop.set()
        self.live = False
        self.pause.configure(state="disabled", text="暂停")
        self.end.configure(state="disabled")
        self.status.set(message)

    def close(self):
        self.stop.set()
        self.root.destroy()
        # 给正在退出的取帧线程留出释放相机及 OpenGL 上下文的时间。
        for worker in self.workers:
            worker.join(timeout=3)

    def options(self):
        win = tk.Toplevel(self.root)
        win.title("识别参数")
        win.resizable(False, False)
        win.transient(self.root)
        win.grab_set()
        form = ttk.Frame(win, padding=18)
        form.pack()
        cfg = self.settings
        values = [
            tk.StringVar(value=v)
            for v in (
                cfg.exposure,
                cfg.sensitivity,
                cfg.min_area,
                cfg.screw_ratio,
                self.rate,
            )
        ]
        fields = [
            "光照校正",
            "边缘灵敏度 (%)",
            "最小面积 (720p 像素²)",
            "螺钉最小长宽比",
            "抽帧上限 (帧/秒)",
        ]
        limits = [(30, 250, 5), (20, 30000, 20), (1.5, 5, 0.05), (1, 60, 1)]
        for i, title in enumerate(fields):
            ttk.Label(form, text=title).grid(
                row=i, column=0, sticky="w", padx=(0, 20), pady=7
            )
            if i == 0:
                widget = ttk.Combobox(
                    form,
                    values=("自动", "提亮", "压暗", "关闭"),
                    textvariable=values[i],
                    state="readonly",
                    width=10,
                )
            else:
                low, high, step = limits[i - 1]
                widget = ttk.Spinbox(
                    form,
                    from_=low,
                    to=high,
                    increment=step,
                    textvariable=values[i],
                    width=10,
                )
            widget.grid(row=i, column=1)
        split = tk.BooleanVar(value=cfg.split)
        ttk.Checkbutton(form, text="分离轻微粘连", variable=split).grid(
            row=5, column=0, pady=14, sticky="w"
        )

        def reset():
            for var, value in zip(values, ["自动", 100, 260, 1.65, DEFAULT_RATE]):
                var.set(value)
            split.set(True)

        def apply():
            try:
                numbers = [
                    cast(var.get())
                    for var, cast in zip(values[1:], [int, int, float, int])
                ]
                for i, (v, (lo, hi, _)) in enumerate(zip(numbers, limits)):
                    if not lo <= v <= hi:
                        raise ValueError(f"{fields[i + 1]} 的范围为 {lo} 至 {hi}")
            except ValueError as exc:
                messagebox.showerror("请检查参数", str(exc), parent=win)
                return
            self.settings = Settings(values[0].get(), *numbers[:3], split.get())
            self.rate = numbers[3]
            self.reset_fps()
            win.destroy()
            self.refresh()

        ttk.Button(form, text="恢复默认", command=reset).grid(
            row=6, column=0, sticky="w"
        )
        ttk.Button(form, text="应用", command=apply).grid(row=6, column=1, sticky="e")

    def save(self):
        if self.bgr is None:
            messagebox.showinfo("保存结果", "请等待第一帧画面。")
            return
        try:
            stem = save_result(ROOT / "results", self.bgr, self.result)
            messagebox.showinfo(
                "保存成功", f"已保存标注图和坐标表\n{stem}.png\n{stem}.csv"
            )
        except OSError as exc:
            messagebox.showerror("保存失败", str(exc))
