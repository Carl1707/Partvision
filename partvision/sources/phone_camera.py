"""Phone camera source over USB using scrcpy.

Raw mode (default):
    Android Camera2 (via scrcpy --video-source=camera) -> H.264 -> MKV stream
    -> Windows named pipe -> PyAV -> BGR frames.  scrcpy requests
    TEMPLATE_RECORD, which keeps continuous autofocus enabled.

Screen mode:
    Mirrors the phone's own camera app (--video-source=display).  Clicking
    the preview sends ``adb shell input tap`` at the same position, which
    gives tap-to-focus on the phone.  Use ``phone_crop`` to cut UI overlays.
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import io
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from ctypes import wintypes
from pathlib import Path

import av
import numpy as np

REPO = Path(__file__).resolve().parents[2]

PIPE_ACCESS_INBOUND = 0x00000001
PIPE_TYPE_BYTE = 0x00000000
PIPE_READMODE_BYTE = 0x00000000
PIPE_WAIT = 0x00000000
ERROR_PIPE_CONNECTED = 535
ERROR_BROKEN_PIPE = 109
ERROR_HANDLE_EOF = 38
CREATE_NO_WINDOW = 0x08000000

if sys.platform == "win32":
    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _CreateNamedPipeW = _k32.CreateNamedPipeW
    _CreateNamedPipeW.restype = wintypes.HANDLE
    _CreateNamedPipeW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
        wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
    ]
    _ConnectNamedPipe = _k32.ConnectNamedPipe
    _ConnectNamedPipe.restype = wintypes.BOOL
    _ConnectNamedPipe.argtypes = [wintypes.HANDLE, wintypes.LPVOID]
    _ReadFile = _k32.ReadFile
    _ReadFile.restype = wintypes.BOOL
    _ReadFile.argtypes = [
        wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID,
    ]
    _CloseHandle = _k32.CloseHandle
    _CloseHandle.restype = wintypes.BOOL
    _CloseHandle.argtypes = [wintypes.HANDLE]
    _OpenThread = _k32.OpenThread
    _OpenThread.restype = wintypes.HANDLE
    _OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _CancelSynchronousIo = _k32.CancelSynchronousIo
    _CancelSynchronousIo.restype = wintypes.BOOL
    _CancelSynchronousIo.argtypes = [wintypes.HANDLE]


def find_scrcpy() -> Path:
    """Locate scrcpy.exe (also used to find the matching adb.exe)."""
    candidates: list[Path] = []
    for key in ("SCRCPY_PATH", "SCRCPY"):
        value = os.environ.get(key)
        if value:
            p = Path(value)
            candidates.append(p / "scrcpy.exe" if p.is_dir() else p)
    found = shutil.which("scrcpy")
    if found:
        candidates.append(Path(found))
    patterns = [
        str(REPO / "scrcpy*" / "scrcpy.exe"),
        str(REPO / "tools" / "scrcpy*" / "scrcpy.exe"),
        str(REPO.parent / "*" / "scrcpy-win64*" / "scrcpy.exe"),
        str(REPO.parent / "scrcpy-win64*" / "scrcpy.exe"),
        str(Path.home() / "scrcpy*" / "scrcpy.exe"),
    ]
    for pattern in patterns:
        candidates.extend(Path(p) for p in glob.glob(pattern))
    for p in candidates:
        if p.is_file():
            return p
    raise RuntimeError(
        "未找到 scrcpy.exe。请下载 scrcpy 并设置环境变量 SCRCPY_PATH 指向 "
        "scrcpy.exe（或所在目录）"
    )


def open_pipe(name: str):
    if sys.platform != "win32":
        raise RuntimeError("手机摄像头管道模式目前仅支持 Windows")
    handle = _CreateNamedPipeW(
        name,
        PIPE_ACCESS_INBOUND,
        PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
        1,
        1 << 16,
        1 << 20,
        0,
        None,
    )
    if not handle or handle == wintypes.HANDLE(-1).value:
        raise OSError(ctypes.get_last_error(), "CreateNamedPipeW 失败")
    return handle


class PipeReader(io.RawIOBase):
    """Read-only file object around a Windows named-pipe handle for PyAV."""

    def __init__(self, handle):
        self._handle = handle

    def readable(self):
        return True

    def seekable(self):
        return False

    def readinto(self, b):
        buf = (ctypes.c_char * len(b)).from_buffer(b)
        read = wintypes.DWORD()
        if not _ReadFile(self._handle, buf, len(b), ctypes.byref(read), None):
            err = ctypes.get_last_error()
            if err in (ERROR_BROKEN_PIPE, ERROR_HANDLE_EOF):
                return 0  # EOF: scrcpy closed the stream
            raise OSError(err, "ReadFile 失败")
        return read.value


def _cancel_sync_io(tid: int) -> bool:
    """Cancel a blocking ConnectNamedPipe so the handle can be closed safely."""
    if sys.platform != "win32" or not tid:
        return False
    thread_handle = _OpenThread(0x0001, False, int(tid))  # THREAD_TERMINATE
    if not thread_handle:
        return False
    try:
        return bool(_CancelSynchronousIo(thread_handle))
    finally:
        _CloseHandle(thread_handle)


def _connect_pipe(handle, proc, timeout: float) -> bool:
    """ConnectNamedPipe with timeout; also succeeds if already connected."""
    state = {"done": False, "ok": False, "tid": 0}

    def waiter():
        state["tid"] = threading.get_native_id()
        ok = _ConnectNamedPipe(handle, None)
        err = ctypes.get_last_error()
        state["ok"] = bool(ok) or err == ERROR_PIPE_CONNECTED
        state["done"] = True

    thread = threading.Thread(target=waiter, daemon=True)
    thread.start()
    deadline = time.monotonic() + timeout
    while not state["done"]:
        if proc.poll() is not None:
            time.sleep(0.05)
            break
        if time.monotonic() >= deadline:
            break
        time.sleep(0.02)
    if not state["done"]:
        # Unblock the waiter before the caller closes the pipe handle;
        # closing a handle with a pending ConnectNamedPipe can hang.
        _cancel_sync_io(state["tid"])
        thread.join(timeout=1.0)
    return bool(state["done"] and state["ok"])


def _odd(value, lo=3):
    return max(lo, int(round(value))) | 1


class PhoneCamera:
    """Adapter with the same interface as USBCamera.  Owned by capture thread."""

    def __init__(self, index: int, cfg: dict):
        self.cfg = dict(cfg)
        self.index = index
        self.mode = str(self.cfg.get("phone_mode", "camera")).lower()
        self.scrcpy = find_scrcpy()
        self.adb = self.scrcpy.parent / ("adb.exe" if sys.platform == "win32" else "adb")
        self.serial = self.cfg.get("phone_serial") or None
        self.pipe_name = rf"\\.\pipe\partvision_phone_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        self.handle = None
        self.proc = None
        self.log = None
        self.container = None
        self.frames = None
        self.crop = self._parse_crop(self.cfg.get("phone_crop", [0, 0, 1, 1]))
        self.full_size: tuple[int, int] | None = None
        self._logical: tuple[int, int] | None = None
        self._first_frame = True
        self._closed = False
        self.last_error = ""
        self._cond = threading.Condition()
        self._latest = None
        self._seq = 0
        self._last_seq = 0
        self._reader_error = None
        self._stop_reader = False
        self._reader = None
        try:
            self.handle = open_pipe(self.pipe_name)
            self.log = tempfile.TemporaryFile()
            # 锁屏时 Android 会拒绝相机直出（画面全黑）；先尝试唤醒并解除无密码锁屏。
            self._adb(["shell", "input", "keyevent", "WAKEUP"], timeout=2)
            self._adb(["shell", "wm", "dismiss-keyguard"], timeout=2)
            if self.mode == "screen":
                # Open the phone's own camera app so its viewfinder + touch
                # focus is visible in the display mirror.
                self._adb(
                    ["shell", "am", "start", "-a",
                     "android.media.action.STILL_IMAGE_CAMERA"],
                    timeout=4,
                )
                time.sleep(float(self.cfg.get("phone_startup_wait", 2.0)))
            self.proc = subprocess.Popen(
                self._command(),
                stdout=subprocess.DEVNULL,
                stderr=self.log,
                creationflags=CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
            timeout = float(self.cfg.get("phone_connect_timeout", 15.0))
            if not _connect_pipe(self.handle, self.proc, timeout):
                raise RuntimeError(self._startup_error("手机摄像头连接超时"))
            self.container = av.open(PipeReader(self.handle), format="matroska", mode="r")
            self.frames = self.container.decode(video=0)
            # 持续解码并只保留最新一帧，避免管道/解码缓冲导致延迟不断累积。
            self._reader = threading.Thread(target=self._reader_loop, daemon=True)
            self._reader.start()
        except Exception:
            self.close()
            raise

    def _reader_loop(self):
        err = None
        try:
            for frame in self.frames:
                if self._stop_reader:
                    return
                img = frame.to_ndarray(format="bgr24")
                if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] != 3:
                    continue
                img = np.ascontiguousarray(img)
                with self._cond:
                    self._latest = img
                    self._seq += 1
                    self._cond.notify_all()
        except Exception as e:  # noqa: BLE001 - surface decoder/pipe errors to read()
            if not self._stop_reader and not self._closed:
                err = f"{type(e).__name__} {e}"
        else:
            if not self._stop_reader and not self._closed:
                err = "手机摄像头连接已断开，请检查 USB 连接并重新选择手机摄像头"
        with self._cond:
            if err is not None and self._reader_error is None:
                self._reader_error = err
            self._cond.notify_all()

    # -- setup ---------------------------------------------------------
    def _parse_crop(self, value):
        try:
            x0, y0, x1, y1 = (float(v) for v in value)
        except Exception:
            x0, y0, x1, y1 = 0.0, 0.0, 1.0, 1.0
        x0, x1 = sorted((min(max(x0, 0.0), 1.0), min(max(x1, 0.0), 1.0)))
        y0, y1 = sorted((min(max(y0, 0.0), 1.0), min(max(y1, 0.0), 1.0)))
        if x1 - x0 < 0.05 or y1 - y0 < 0.05:
            x0, y0, x1, y1 = 0.0, 0.0, 1.0, 1.0
        return x0, y0, x1, y1

    def _command(self) -> list[str]:
        cfg = self.cfg
        width = int(cfg.get("width", 1280))
        height = int(cfg.get("height", 720))
        fps = int(cfg.get("phone_fps", cfg.get("fps", 60)))
        cmd = [
            str(self.scrcpy),
            "--no-audio",
            "--no-control",
            "--no-window",
            "--record-format=mkv",
            f"--record={self.pipe_name}",
        ]
        if self.serial:
            cmd.append(f"--serial={self.serial}")
        if self.mode == "screen":
            cmd += ["--video-source=display", f"--max-size={max(width, height)}", f"--max-fps={fps}"]
        else:
            cmd += [
                "--video-source=camera",
                f"--camera-size={width}x{height}",
                f"--camera-fps={fps}",
            ]
            camera_id = cfg.get("phone_camera_id", -1)
            if camera_id is not None and int(camera_id) >= 0:
                cmd.append(f"--camera-id={int(camera_id)}")
            else:
                # First back camera (usually the main autofocus lens).
                facing = str(cfg.get("phone_camera_facing", "back")).lower()
                if facing not in ("back", "front", "external"):
                    facing = "back"
                cmd.append(f"--camera-facing={facing}")
            if cfg.get("phone_torch"):
                cmd.append("--camera-torch")
            zoom = float(cfg.get("phone_zoom", 1.0) or 1.0)
            if zoom > 1.0:
                cmd.append(f"--camera-zoom={zoom:g}")
        return cmd

    def _adb_command(self, args: list[str]) -> list[str]:
        cmd = [str(self.adb)]
        if self.serial:
            cmd += ["-s", self.serial]
        return cmd + args

    def _adb(self, args: list[str], timeout: float = 4.0) -> subprocess.CompletedProcess:
        if not self.adb.is_file():
            raise RuntimeError(f"未找到 adb.exe：{self.adb}")
        return subprocess.run(
            self._adb_command(args),
            capture_output=True,
            timeout=timeout,
            creationflags=CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )

    def _startup_error(self, message: str) -> str:
        tail = text = ""
        try:
            if self.proc is not None and self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
            if self.log is not None:
                self.log.seek(0)
                text = self.log.read().decode("utf-8", "replace").strip()
                if text:
                    tail = text.splitlines()[-1]
        except Exception:
            pass
        detail = f"：{tail}" if tail else ""
        low = text.lower()
        if "adb device" in low or "device not found" in low or "server connection failed" in low:
            detail += "（请检查 USB 数据线、开发者选项里的 USB 调试和手机上的授权弹窗）"
        return message + detail

    # -- frames --------------------------------------------------------
    def read(self, dt: float, opt: dict) -> tuple[np.ndarray, dict]:
        err = None
        closed = False
        full = None
        with self._cond:
            timeout = float(self.cfg.get("phone_read_timeout", 5.0))
            deadline = time.monotonic() + timeout
            while (
                self._seq <= self._last_seq
                and self._reader_error is None
                and not self._closed
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    err = "读取超时，请检查 USB 连接"
                    break
                self._cond.wait(remaining)
            if err is None:
                if self._seq > self._last_seq:
                    full = self._latest
                    self._last_seq = self._seq
                else:
                    closed = self._closed
                    err = self._reader_error or "未收到画面"
        if full is None:
            if closed:
                raise RuntimeError("手机摄像头已关闭")
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(self._startup_error("手机摄像头已断开"))
            raise RuntimeError(f"手机摄像头读取失败：{err}")
        self.full_size = (full.shape[1], full.shape[0])
        if self._first_frame:
            self._first_frame = False
            if self.mode == "screen" and self.cfg.get("phone_center_focus", True):
                self.tap(0.5, 0.5)
        if self.mode == "screen" and self.crop != (0.0, 0.0, 1.0, 1.0):
            h, w = full.shape[:2]
            x0, y0, x1, y1 = self.crop
            px0, py0 = int(round(x0 * w)), int(round(y0 * h))
            px1, py1 = int(round(x1 * w)), int(round(y1 * h))
            if px1 - px0 > 4 and py1 - py0 > 4:
                full = np.ascontiguousarray(full[py0:py1, px0:px1])
        return full, {}

    # -- focus ---------------------------------------------------------
    def _logical_size(self) -> tuple[int, int]:
        if self._logical is not None:
            return self._logical
        w = h = 0
        try:
            res = self._adb(["shell", "wm", "size"], timeout=3)
            text = (res.stdout or b"").decode("utf-8", "replace")
            for line in reversed(text.splitlines()):
                if "size:" in line and "x" in line:
                    ww, hh = line.split("size:", 1)[1].strip().lower().split("x")
                    w, h = int(ww), int(hh.split()[0])
                    if w > 0 and h > 0:
                        break
        except Exception:
            w = h = 0
        if w <= 0 or h <= 0:
            w, h = self.full_size or (0, 0)
        if self.full_size and self.full_size[0] and self.full_size[1]:
            fw, fh = self.full_size
            if (fw > fh) != (w > h):
                w, h = h, w
        self._logical = (w, h)
        return self._logical

    def tap(self, fx: float, fy: float) -> bool:
        """Tap to focus at a normalized point of the currently shown frame."""
        if self.mode != "screen" or self._closed:
            return False
        try:
            fx = min(max(float(fx), 0.0), 1.0)
            fy = min(max(float(fy), 0.0), 1.0)
            x0, y0, x1, y1 = self.crop
            gx = x0 + fx * (x1 - x0)
            gy = y0 + fy * (y1 - y0)
            w, h = self._logical_size()
            if w <= 0 or h <= 0:
                return False
            px = int(round(min(max(gx, 0.0), 1.0) * w))
            py = int(round(min(max(gy, 0.0), 1.0) * h))
            res = self._adb(["shell", "input", "tap", str(px), str(py)], timeout=3)
            if res.returncode != 0:
                self.last_error = (res.stderr or b"").decode("utf-8", "replace").strip()
                return False
            return True
        except Exception as e:  # noqa: BLE001 - focus tap failure must not crash capture
            self.last_error = f"{type(e).__name__} {e}"
            return False

    # -- shutdown ------------------------------------------------------
    def close(self):
        if self._closed:
            return
        self._closed = True
        self._stop_reader = True
        try:
            with self._cond:
                self._cond.notify_all()
            if self.proc is not None and self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
            if self.handle is not None:
                try:
                    _CloseHandle(self.handle)
                except Exception:
                    pass
                self.handle = None
            if self._reader is not None:
                self._reader.join(timeout=2.0)
                self._reader = None
            if self.container is not None:
                try:
                    self.container.close()
                except Exception:
                    pass
                self.container = None
                self.frames = None
        finally:
            self.proc = None
            if self.log is not None:
                try:
                    self.log.close()
                except Exception:
                    pass
                self.log = None
            if self.mode == "screen":
                try:
                    self._adb(["shell", "input", "keyevent", "KEYCODE_HOME"], timeout=2)
                except Exception:
                    pass


def _preview():
    from partvision.settings import DEFAULT
    from partvision.image_io import write_image

    parser = argparse.ArgumentParser(description="手机摄像头预览 / 对焦测试")
    parser.add_argument("--mode", choices=("camera", "screen"),
                        help="camera=相机直出（连续自动对焦），screen=镜像相机App（点击画面对焦）")
    parser.add_argument("--camera-id", type=int, help="scrcpy 相机编号，-1 为自动后置")
    parser.add_argument("--camera-facing", choices=("back", "front"), help="测试其它朝向")
    parser.add_argument("--size", default=None, help="采集分辨率，如 1280x720")
    parser.add_argument("--fps", type=int, help="采集帧率，默认 60")
    parser.add_argument("--torch", action="store_true", help="打开闪光灯（帮助对焦/补光）")
    parser.add_argument("--zoom", type=float, help="相机变焦倍数，如 1.5")
    parser.add_argument("--crop", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"),
                        help="screen 模式裁剪比例，如 0 0.1 1 0.8")
    parser.add_argument("--list-cameras", action="store_true", help="列出手机摄像头编号后退出")
    parser.add_argument("--save", help="保存第 30 帧后退出，用于验证画面")
    args = parser.parse_args()

    if args.list_cameras:
        exe = find_scrcpy()
        return subprocess.call([str(exe), "--list-cameras"])

    cfg = DEFAULT.copy()
    if args.mode:
        cfg["phone_mode"] = args.mode
    if args.camera_id is not None:
        cfg["phone_camera_id"] = args.camera_id
        cfg["phone_camera_facing"] = args.camera_facing
    if args.size:
        w, h = args.size.lower().split("x")
        cfg["width"], cfg["height"] = int(w), int(h)
    if args.fps:
        cfg["phone_fps"] = args.fps
    if args.torch:
        cfg["phone_torch"] = True
    if args.zoom:
        cfg["phone_zoom"] = args.zoom
    if args.crop:
        cfg["phone_crop"] = args.crop

    cam = PhoneCamera(0, cfg)
    try:
        if args.save:
            for _ in range(30):
                img, _ = cam.read(0.033, cfg)
            write_image(args.save, img)
            print(f"saved {args.save}, shape={img.shape}")
            return 0
        # opencv-python-headless has no GUI; use PySide6 like the main app
        from PySide6.QtCore import Qt, QTimer
        from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget
        from partvision.gui.widgets import View

        app = QApplication.instance() or QApplication(sys.argv[:1])
        screen_mode = cfg["phone_mode"] == "screen"
        win = QWidget()
        win.setWindowTitle("PartVision · 手机摄像头预览")
        win.resize(1000, 680)
        col = QVBoxLayout(win)
        status = QLabel(
            "点击画面对焦（ESC 关闭）" if screen_mode
            else "连续自动对焦 · 按 ESC 关闭"
        )
        view = View()
        view.show_frame(None, note="正在连接手机摄像头…")
        col.addWidget(status)
        col.addWidget(view, 1)

        def on_click(fx, fy):
            if not screen_mode:
                return
            ok = cam.tap(fx, fy)
            status.setText("已发送对焦点击" if ok else f"对焦失败：{cam.last_error or '未知错误'}")

        view.click.connect(on_click)
        timer = QTimer(win)
        timer.setTimerType(Qt.PreciseTimer)

        def tick():
            try:
                img, _ = cam.read(0.033, cfg)
            except RuntimeError as e:
                timer.stop()
                view.show_frame(None, note=str(e))
                return
            view.show_frame(img)

        timer.timeout.connect(tick)
        timer.start(1)
        app.aboutToQuit.connect(cam.close)
        win.show()
        app.exec()
    except KeyboardInterrupt:
        pass
    finally:
        cam.close()
    return 0


if __name__ == "__main__":
    sys.exit(_preview())
