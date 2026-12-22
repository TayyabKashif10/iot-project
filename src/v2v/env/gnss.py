"""Satellite positioning: slowly drifting bias plus white noise."""

from __future__ import annotations

import math

from v2v import rng
from v2v.config import GnssConfig


class Gnss:
    """Error is generated with unit variance and then scaled, so sweeping
    ``bias_std`` stretches the same error history instead of drawing a new one."""

    def __init__(self, cfg: GnssConfig, seed: int, vehicle: int, dt: float):
        self.cfg, self.seed, self.vehicle = cfg, seed, vehicle
        self.phi = math.exp(-dt / cfg.bias_tau)
        self.kick = math.sqrt(1 - self.phi ** 2)
        self.bx, self.by = rng.normal2(seed, "gnss-bias0", vehicle)

    def fix(self, tick: int, x: float, y: float, speed: float) -> tuple[float, float, float]:
        c = self.cfg
        n1, n2 = rng.normal2(self.seed, "gnss-bias", self.vehicle, tick)
        w1, w2 = rng.normal2(self.seed, "gnss-white", self.vehicle, tick)
        self.bx = self.phi * self.bx + self.kick * n1
        self.by = self.phi * self.by + self.kick * n2
        v = speed + c.speed_std * rng.normal(self.seed, "gnss-speed", self.vehicle, tick)
        return (x + c.bias_std * self.bx + c.white_std * w1, y + c.bias_std * self.by + c.white_std * w2,
                max(0.0, v))
