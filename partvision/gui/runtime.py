"""Optional X11 runtime from an extracted distribution package, scoped to this process."""

import ctypes
import sys

from partvision.settings import ROOT

UI_FONT = "Microsoft YaHei UI" if sys.platform == "win32" else "Noto Sans CJK SC"
MONO_FONT = "Consolas" if sys.platform == "win32" else "DejaVu Sans Mono"


def stylesheet():
    css = (ROOT / "gui" / "theme.qss").read_text(encoding="utf-8")
    return (
        css.replace("Noto Sans CJK SC", UI_FONT)
        .replace("DejaVu Sans Mono", MONO_FONT)
        .replace(
            "DejaVu Sans", "Segoe UI" if sys.platform == "win32" else "DejaVu Sans"
        )
    )


def prepare():
    if sys.platform.startswith("linux"):
        local = ROOT.parent / ".runtime" / "libxcb-cursor.so.0"
        if not local.is_file():
            local = ROOT / ".runtime" / "libxcb-cursor.so.0"
        if local.is_file():
            ctypes.CDLL(str(local), mode=ctypes.RTLD_GLOBAL)
