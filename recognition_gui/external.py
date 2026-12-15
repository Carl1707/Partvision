"""仅用于用户选择的外部 PartVision 副本，使用该副本的环境隔离导入。"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np


class ExternalCamera:
    """使用对方项目的 .venv，避免当前课程环境和 MuJoCo 版本互相干扰。"""

    def __init__(self, directory):
        root = Path(directory).resolve()
        if (
            root.name == "partvision"
            and (root.parent / "vision/detector.py").is_file()
            and (root.parent / "pyproject.toml").is_file()
        ):
            root = root.parent
        python = root / (
            ".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python"
        )
        if not any(
            (base / "sources/simulation_camera.py").is_file()
            for base in (root, root / "partvision")
        ):
            raise ValueError("请选择 PartVision 仓库根目录。")
        if not python.is_file():
            raise ValueError("未找到仿真环境 .venv，请按 README 中的步骤安装。")
        self.proc = subprocess.Popen(
            [str(python), str(Path(__file__).resolve())],
            cwd=root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    def read(self, dt, opt):
        self.proc.stdin.write(f"{dt}\n".encode())
        self.proc.stdin.flush()
        shape = self.proc.stdout.readline(64).split()
        if len(shape) != 2:
            raise RuntimeError(
                "仿真未返回图像，请检查 PartVision 环境、OpenGL 和终端报错。"
            )
        h, w = map(int, shape)
        data = self.proc.stdout.read(h * w * 3)
        return np.frombuffer(data, np.uint8).reshape(h, w, 3), {}

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=2)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            self.proc.kill()
            self.proc.wait()
        finally:
            self.proc.stdout.close()


def main():
    import tomllib

    import cv2

    root = Path.cwd()
    sys.path.insert(0, str(root))
    # 让仿真库的普通 print 走 stderr，避免混入像素流。
    output = sys.stdout.buffer
    sys.stdout = sys.stderr
    if (root / "partvision/sources/simulation_camera.py").is_file():
        from partvision.sources.simulation_camera import SimulationCamera

        root = root / "partvision"
    else:
        from sources.simulation_camera import SimulationCamera

    # 仿真和检测同时运行，避免两边都占用全部 CPU 核心。
    cv2.setNumThreads(2)
    cfg = tomllib.loads((root / "configs/default.toml").read_text(encoding="utf-8"))
    opt = dict(cfg, mode=0, gain=1.0)
    camera = SimulationCamera(cfg)
    try:
        for line in sys.stdin:
            bgr, _ = camera.read(float(line), opt)
            h, w = bgr.shape[:2]
            output.write(f"{h} {w}\n".encode())
            output.write(memoryview(bgr).cast("B"))
            output.flush()
    finally:
        camera.close()


if __name__ == "__main__":
    main()
