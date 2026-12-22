"""Normal driving: cruising, slowing for turns, following. And a human's reaction to a warning."""

from __future__ import annotations

import math

from v2v.roadmap import Route


def cruise_accel(route: Route, s: float, v: float, cruise: float, max_accel: float, comfort: float,
                 junction_speed: float | None = None) -> float:
    """Free-road acceleration, looking ahead to slower sections of the route."""
    target = cruise
    look = v * v / (2 * comfort) + 5
    for lo, hi, limit in route.limits:
        if hi > s and lo - s < look:
            target = min(target, math.sqrt(limit ** 2 + 2 * comfort * max(0.0, lo - s - 0.5)))
    if junction_speed is not None:
        for c in route.crossings:
            if s < c.exit and c.entry - s < look:
                target = min(target, math.sqrt(junction_speed ** 2 + 2 * comfort * max(0.0, c.entry - s - 0.5)))
    return min(max((target - v) / 0.4, -1.4 * comfort), max_accel)


def follow_accel(v: float, gap: float, lead_v: float, cruise: float, headway: float, min_gap: float,
                 max_accel: float, comfort: float) -> float:
    """Intelligent Driver Model, limited to comfortable braking (emergencies are the policy's job)."""
    want = min_gap + max(0.0, v * headway + v * (v - lead_v) / (2 * math.sqrt(max_accel * comfort)))
    a = max_accel * (1 - (v / max(cruise, 0.1)) ** 4 - (want / max(gap, 0.1)) ** 2)
    return max(a, -comfort)


class HumanDriver:
    """Only warned, never assisted: starts braking one reaction time after the warning."""

    def __init__(self, reaction: float, decel: float):
        self.reaction, self.decel = reaction, decel
        self.warned_at: float | None = None

    def command(self, t: float, warning: bool, nominal: float) -> float:
        if not warning:
            self.warned_at = None
            return nominal
        if self.warned_at is None:
            self.warned_at = t
        return -self.decel if t - self.warned_at >= self.reaction else nominal
