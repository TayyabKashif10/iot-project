"""On-board sensor: range, field of view, occlusion, noise. Output is anonymous."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from v2v import rng
from v2v.config import SensorConfig
from v2v.geometry import Box, visible_fraction, wrap


@dataclass(frozen=True)
class Detection:
    """A measured object, relative to the observing car's position (world axes)."""

    dx: float
    dy: float
    heading: float
    speed: float
    length: float
    width: float


class Sensor:
    def __init__(self, cfg: SensorConfig, seed: int, buildings: np.ndarray):
        self.cfg, self.seed, self.buildings = cfg, seed, buildings

    def scan(self, me: int, tick: int, boxes: dict[int, Box], speeds: dict[int, float]) -> list[Detection]:
        c = self.cfg
        x, y, h, *_ = boxes[me]
        near = {i: b for i, b in boxes.items() if i != me and math.hypot(b[0] - x, b[1] - y) <= c.range + 10}
        if not near:
            return []
        out = []
        cars = np.array(list(near.values()))
        order = list(near)
        for k, i in enumerate(order):
            b = near[i]
            dx, dy = b[0] - x, b[1] - y
            if math.hypot(dx, dy) > c.range:
                continue
            if c.fov_deg < 360 and abs(wrap(math.atan2(dy, dx) - h)) > math.radians(c.fov_deg / 2):
                continue
            blockers = np.vstack([self.buildings, np.delete(cars, k, axis=0)])
            if visible_fraction((x, y), b, blockers) < c.min_visible:
                continue
            n1, n2 = rng.normal2(self.seed, "sensor-pos", me, i, tick)
            n3, n4 = rng.normal2(self.seed, "sensor-vel", me, i, tick)
            out.append(Detection(dx + n1 * c.pos_std, dy + n2 * c.pos_std,
                                 b[2] + n4 * math.radians(c.heading_std_deg),
                                 max(0.0, speeds[i] + n3 * c.speed_std), 2 * b[3], 2 * b[4]))
        return out
