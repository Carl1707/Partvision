"""Optional X11 runtime from an extracted distribution package, scoped to this process."""

import ctypes
import sys
from pathlib import Path


def prepare():
    if sys.platform.startswith("linux"):
        local = (
            Path(__file__).resolve().parents[1]
            / ".runtime/usr/lib/x86_64-linux-gnu/libxcb-cursor.so.0"
        )
        if local.is_file():
            ctypes.CDLL(str(local), mode=ctypes.RTLD_GLOBAL)
