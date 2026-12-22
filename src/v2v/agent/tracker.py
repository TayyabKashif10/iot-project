"""What a car believes about the cars around it.

Two sources: anonymous local detections, filtered over time, and V2V messages,
extrapolated from their timestamp to now. Tracks from both that describe the
same object are merged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from v2v.agent.messages import Message
from v2v.geometry import wrap

ACCEL_STD = 1.5       # m/s^2, how unpredictably cars change speed while we are not looking
JERK_STD = 12.0       # m/s^3, process noise for the local acceleration estimate
DROP_AFTER = 0.5      # s, forget a local track not seen for this long


@dataclass(frozen=True)
class Track:
    x: float
    y: float
    heading: float
    speed: float
    accel: float
    length: float
    width: float
    sigma: float            # m, position uncertainty now
    source: str             # "local", "v2v" or "fused"
    age: float              # s since the underlying state was measured
    sender: int = -1
    turn: str = "?"
    yielding: bool = False


def extrapolate(speed: float, accel: float, dt: float) -> tuple[float, float]:
    """Distance and speed after ``dt`` at constant acceleration, never reversing."""
    if accel < 0 and speed + accel * dt < 0:
        return speed * speed / (-2 * accel), 0.0
    return speed * dt + accel * dt * dt / 2, speed + accel * dt


class _Local:
    """Kalman filter: isotropic position, and (speed, acceleration)."""

    def __init__(self, d, x, y, t, pos_std, speed_std):
        self.x, self.y, self.heading, self.v, self.a = x, y, d.heading, d.speed, 0.0
        self.length, self.width = d.length, d.width
        self.p = pos_std ** 2
        self.pvv, self.pva, self.paa = speed_std ** 2, 0.0, 9.0
        self.t = self.seen = t
        self.hits = 1

    def predict(self, t):
        dt = t - self.t
        if dt <= 0:
            return
        ds, self.v = extrapolate(self.v, self.a, dt)
        self.x += ds * math.cos(self.heading)
        self.y += ds * math.sin(self.heading)
        self.p += self.pvv * dt * dt + (0.5 * ACCEL_STD * dt * dt) ** 2 + 0.01 * dt
        q = JERK_STD ** 2
        self.pvv += 2 * dt * self.pva + dt * dt * self.paa + q * dt ** 4 / 4
        self.pva += dt * self.paa + q * dt ** 3 / 2
        self.paa += q * dt * dt
        self.t = t

    def update(self, d, x, y, t, pos_std, speed_std):
        k = self.p / (self.p + pos_std ** 2)
        self.x += k * (x - self.x)
        self.y += k * (y - self.y)
        self.p *= 1 - k
        s = self.pvv + speed_std ** 2
        kv, ka, r = self.pvv / s, self.pva / s, d.speed - self.v
        self.v, self.a = max(0.0, self.v + kv * r), self.a + ka * r
        self.paa -= ka * self.pva
        self.pva *= 1 - kv
        self.pvv *= 1 - kv
        self.heading = float(wrap(self.heading + 0.5 * wrap(d.heading - self.heading)))
        self.seen, self.hits = t, self.hits + 1


class Tracker:
    def __init__(self, pos_std: float, speed_std: float, confirm: int, stale_after: float, compensate: bool):
        self.pos_std, self.speed_std, self.confirm = pos_std, speed_std, confirm
        self.stale_after, self.compensate = stale_after, compensate
        self.local: list[_Local] = []
        self.remote: dict[int, Message] = {}

    def add_detections(self, t: float, x0: float, y0: float, detections) -> None:
        """One sensor frame, given relative to our own position (x0, y0)."""
        for tr in self.local:
            tr.predict(t)
        pairs = sorted((math.hypot(tr.x - x0 - d.dx, tr.y - y0 - d.dy), i, j)
                       for i, tr in enumerate(self.local) for j, d in enumerate(detections)
                       if abs(tr.x - x0 - d.dx) < 4 and abs(tr.y - y0 - d.dy) < 4)
        used_t, used_d = set(), set()
        for dist, i, j in pairs:
            if i in used_t or j in used_d or dist > 1.5 + 3 * math.sqrt(self.local[i].p):
                continue
            used_t.add(i); used_d.add(j)
            d = detections[j]
            self.local[i].update(d, x0 + d.dx, y0 + d.dy, t, self.pos_std, self.speed_std)
        self.local = [tr for i, tr in enumerate(self.local)
                      if i in used_t or (tr.hits >= self.confirm and t - tr.seen <= DROP_AFTER)]
        self.local += [_Local(d, x0 + d.dx, y0 + d.dy, t, self.pos_std, self.speed_std)
                       for j, d in enumerate(detections) if j not in used_d]

    def add_message(self, m: Message) -> None:
        old = self.remote.get(m.sender)
        if old is None or m.t > old.t:                 # late packets never overwrite newer ones
            self.remote[m.sender] = m

    def shift(self, dx: float, dy: float) -> None:
        """Our own position estimate was corrected; move relative measurements with it."""
        for tr in self.local:
            tr.x += dx
            tr.y += dy

    def _remote_now(self, m: Message, t: float) -> Track:
        age = max(0.0, t - m.t)
        ds, v = extrapolate(m.speed, m.accel, age) if self.compensate else (0.0, m.speed)
        # Without compensation the receiver takes the packet at face value, as if it were current.
        s = math.hypot(m.pos_std, 0.5 * ACCEL_STD * age * age) if self.compensate else m.pos_std
        return Track(m.x + ds * math.cos(m.heading), m.y + ds * math.sin(m.heading), m.heading, v,
                     m.accel if v > 0 else 0.0, m.length, m.width, s, "v2v", age, m.sender, m.turn, m.yielding)

    def tracks(self, t: float) -> list[Track]:
        self.remote = {i: m for i, m in self.remote.items() if t - m.t <= self.stale_after}
        remote = [self._remote_now(m, t) for m in self.remote.values()]
        out, used = [], set()
        for tr in self.local:
            tr.predict(t)
            if tr.hits < self.confirm:
                continue
            own = Track(tr.x, tr.y, tr.heading, tr.v, tr.a, tr.length, tr.width, math.sqrt(tr.p), "local", t - tr.seen)
            best, best_d = None, math.inf
            for j, r in enumerate(remote):
                if j in used or abs(wrap(r.heading - own.heading)) > 0.6 or abs(r.speed - own.speed) > 4:
                    continue
                d = math.hypot(r.x - own.x, r.y - own.y)
                if d < min(best_d, 2.0 + 2.5 * math.hypot(r.sigma, own.sigma)):
                    best, best_d = j, d
            if best is None:
                out.append(own)
                continue
            used.add(best)
            out.append(fuse(own, remote[best]))
        return out + [r for j, r in enumerate(remote) if j not in used]


def fuse(own: Track, r: Track) -> Track:
    """Merge two estimates whose errors may be correlated.

    With isotropic uncertainty, covariance intersection reduces to keeping the
    more certain estimate of each quantity. Local sensing wins on position;
    a fresh message wins on acceleration, which a sensor can only infer.
    """
    pos = own if own.sigma <= r.sigma else r
    return replace(pos, speed=own.speed, accel=r.accel if r.age < 0.4 else own.accel, source="fused",
                   age=min(own.age, r.age), sender=r.sender, turn=r.turn, yielding=r.yielding)
