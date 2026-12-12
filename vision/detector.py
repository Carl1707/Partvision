"""Only BGR pixels cross this interface. None means no algorithm installed."""

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Box:
    kind: int  # 0 coin, 1 nut, 2 screw
    xywh: tuple[int, int, int, int]


@dataclass
class Result:
    boxes: list[Box]
    stages: dict[str, np.ndarray] = field(default_factory=dict)  # uint8 gray or BGR


class Detector:
    def process(self, bgr: np.ndarray) -> Result | None:
        return None
