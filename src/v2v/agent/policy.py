"""From threats to action: NORMAL -> WARN -> BRAKE -> EMERGENCY, with hysteresis."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum

from v2v.agent.predictor import Threat
from v2v.config import PolicyConfig


class State(IntEnum):
    NORMAL = 0
    WARN = 1
    BRAKE = 2
    EMERGENCY = 3


@dataclass
class Decision:
    state: State
    accel: float
    threat: Threat | None
    yielding: bool


class Policy:
    def __init__(self, cfg: PolicyConfig, max_decel: float):
        self.cfg, self.max_decel = cfg, max_decel
        self.state = State.NORMAL
        self.calm_since: float | None = None

    def threshold(self, th: Threat) -> float:
        """The car with right of way holds back longer before it brakes."""
        return self.cfg.brake_decel if th.must_yield or th.leader else self.cfg.priority_brake_decel

    @staticmethod
    def _same(active: list[Threat]) -> Threat:
        return max(active, key=lambda th: (th.required_decel, -th.ttc))

    def decide(self, t: float, v: float, nominal: float, threats: list[Threat], before_line: bool) -> Decision:
        c = self.cfg
        active = [th for th in threats if th.required_decel > 0]
        level, accel, worst, yielding = State.NORMAL, nominal, None, False
        for th in active:
            need, limit = th.required_decel, self.threshold(th)
            if math.isinf(need):
                lv = State.EMERGENCY if th.braking_helps else State.WARN
            elif need >= max(limit, c.emergency_decel):
                lv = State.EMERGENCY
            elif need >= limit:
                lv = State.BRAKE
            elif self.state >= State.BRAKE and th is self._same(active):
                lv = State.BRAKE            # keep braking until the conflict is gone, not merely easier
            elif need >= c.warn_decel:
                lv = State.WARN
            else:
                lv = State.NORMAL
            if lv == State.EMERGENCY:
                a = -self.max_decel
            elif lv == State.BRAKE:
                a = -min(need * 1.1 + 0.2, self.max_decel)
            elif th.must_yield or th.leader:
                a = min(nominal, 0.0)                   # never accelerate into a predicted conflict
                if v < 3.0 and before_line:
                    a, yielding = min(a, -c.brake_decel), True   # wait at the line
            else:
                a = nominal
            yielding |= th.must_yield and lv >= State.BRAKE
            accel = min(accel, a)
            if worst is None or (lv, need, -th.ttc) > (level, worst.required_decel, -worst.ttc):
                worst = th
            level = max(level, lv)
        if level >= self.state:
            self.calm_since = None
        elif self.state >= State.WARN:
            self.calm_since = t if self.calm_since is None else self.calm_since
            if t - self.calm_since < c.release_hold - 1e-9:
                accel = min(accel, 0.0)                 # hold briefly rather than chatter
                level = self.state
            else:
                self.calm_since = None
        self.state = level
        return Decision(level, accel, worst, yielding)
