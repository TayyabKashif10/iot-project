"""Brakes and engine: dead time, first-order lag and hard limits."""

from __future__ import annotations

import math
from collections import deque


class Actuator:
    def __init__(self, dt: float, max_accel: float, max_decel: float, dead_time: float, tau: float):
        self.dt, self.max_accel, self.max_decel = dt, max_accel, max_decel
        self.queue = deque([0.0] * round(dead_time / dt))
        self.blend = 1.0 - math.exp(-dt / tau) if tau > 0 else 1.0
        self.accel = 0.0

    def step(self, speed: float, command: float) -> float:
        """Speed after one step; ``self.accel`` is what the wheels deliver."""
        self.queue.append(min(max(command, -self.max_decel), self.max_accel))
        self.accel += self.blend * (self.queue.popleft() - self.accel)
        new = max(0.0, speed + self.accel * self.dt)
        if new == 0.0 and self.accel < 0:
            self.accel = 0.0
        return new
