"""兼容在编程实践目录运行 python app.py。实际入口在 recognition_gui。"""

import subprocess
from pathlib import Path


if __name__ == "__main__":
    repo = Path(__file__).resolve().parent
    python = repo / ".venv/Scripts/python.exe"
    command = [str(python)] if python.is_file() else ["uv", "run", "--locked", "python"]
    raise SystemExit(subprocess.call([*command, "-m", "recognition_gui"], cwd=repo))
