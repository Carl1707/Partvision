import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT = dict(
    tomllib.loads((ROOT / "configs/default.toml").read_text(encoding="utf-8")),
    mode=0,
    move=(0, 0),
    target=None,
    gain=1.0,
)
