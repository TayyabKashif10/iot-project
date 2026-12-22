"""The radio channel between cars.

``simple``   range, delay, jitter and average loss, as in the proposal; losses
             are independent or bursty (Gilbert-Elliott).
``physical`` received power from distance and buildings (Mangel et al. 2011,
             VirtualSource11p, around corners), fading, and channel load.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np
from scipy.special import gammaincinv

from v2v import rng
from v2v.config import RadioConfig
from v2v.geometry import segments_blocked


@dataclass(frozen=True)
class Streets:
    """Street layout, needed for propagation around corners."""

    junctions: tuple[tuple[float, float], ...] = ()
    width: float = 12.0            # m, building to building
    wall: float = 5.0              # m, transmitter to nearest building


@dataclass(frozen=True)
class PacketEvent:
    t: float
    tx: int
    rx: int
    arrives: float | None          # None if lost
    reason: str                    # "ok", "range", "loss", "signal", "collision"


class Channel:
    def __init__(self, cfg: RadioConfig, seed: int, buildings: np.ndarray, streets: Streets, rate_hz: float,
                 log: bool = False):
        self.cfg, self.seed, self.buildings, self.streets, self.rate = cfg, seed, buildings, streets, rate_hz
        self.queue: list = []
        self.count = 0
        self.sent: dict[int, int] = {}
        self.bad: dict[tuple[int, int], bool] = {}
        self.stats = {"ok": 0, "range": 0, "loss": 0, "signal": 0, "collision": 0}
        self.events: list[PacketEvent] | None = [] if log else None

    def broadcast(self, t: float, tx: int, data: bytes, where: dict[int, tuple[float, float]]) -> None:
        """Offer one packet to every other radio in ``where``."""
        seq = self.sent.get(tx, 0)
        self.sent[tx] = seq + 1
        load = self._load(tx, where) if self.cfg.model == "physical" else 0.0
        for rx in where:
            if rx == tx:
                continue
            reason, delay = self._link(tx, rx, seq, where[tx], where[rx], load)
            self.stats[reason] += 1
            arrives = t + delay if reason == "ok" else None
            if arrives is not None:
                self.count += 1
                heapq.heappush(self.queue, (arrives, self.count, rx, data))
            if self.events is not None and reason != "range":
                self.events.append(PacketEvent(t, tx, rx, arrives, reason))

    def deliver(self, t: float) -> dict[int, list[bytes]]:
        out: dict[int, list[bytes]] = {}
        while self.queue and self.queue[0][0] <= t + 1e-9:
            _, _, rx, data = heapq.heappop(self.queue)
            out.setdefault(rx, []).append(data)
        return out

    @property
    def delivery_ratio(self) -> float:
        n = sum(v for k, v in self.stats.items() if k != "range")
        return self.stats["ok"] / n if n else math.nan

    def _link(self, tx, rx, seq, p, q, load) -> tuple[str, float]:
        c = self.cfg
        delay = c.delay + (c.jitter * rng.uniform(self.seed, "jitter", tx, rx, seq) if c.jitter else 0.0)
        d = math.hypot(p[0] - q[0], p[1] - q[1])
        if c.model == "simple" and d > c.range:
            return "range", delay
        if c.loss > 0 and self._dropped(tx, rx, seq):
            return "loss", delay
        if c.model == "physical":
            if self.received_power(tx, rx, seq, p, q) < c.sensitivity_dbm:
                return "signal", delay
            if rng.uniform(self.seed, "mac", tx, rx, seq) > math.exp(-2 * c.hidden_fraction * load):
                return "collision", delay
            g = min(load, 0.95)
            delay += self._airtime() * (1 + g / (1 - g))
        return "ok", delay

    def _dropped(self, tx, rx, seq) -> bool:
        p, burst = self.cfg.loss, self.cfg.burst_length
        u = rng.uniform(self.seed, "loss", tx, rx, seq)
        if burst <= 1.0 or p >= 1.0:
            return u < p
        # Gilbert-Elliott: mean run of losses = burst, long-run loss = p.
        leave_good = min(1.0, p / (burst * (1 - p)))
        bad = self.bad.get((tx, rx))
        bad = u < p if bad is None else (u >= 1 / burst if bad else u < leave_good)
        self.bad[tx, rx] = bad
        return bad

    def _airtime(self) -> float:
        return self.cfg.packet_bytes * 8 / (self.cfg.bitrate_mbps * 1e6) + 40e-6

    def _load(self, tx, where) -> float:
        """Fraction of time the channel is occupied around the transmitter."""
        x, y = where[tx]
        n = sum(1 for i, (a, b) in where.items() if i != tx and math.hypot(a - x, b - y) < self.cfg.range)
        return (n + self.cfg.background_vehicles) * self.rate * self._airtime()

    def received_power(self, tx, rx, seq, p, q) -> float:
        c = self.cfg
        lam = 299.792458 / (c.carrier_ghz * 1e3)
        d = max(1.0, math.hypot(p[0] - q[0], p[1] - q[1]))
        blocked = len(self.buildings) and bool(segments_blocked(p, np.array([q], dtype=float), self.buildings)[0])
        if not blocked:
            loss = 20 * math.log10(4 * math.pi / lam) + 10 * c.los_exponent * math.log10(d)
            u = rng.uniform(self.seed, "fading", tx, rx, seq)
            fade = 10 * math.log10(max(float(gammaincinv(c.los_nakagami_m, u)) / c.los_nakagami_m, 1e-9))
        else:
            loss = self._corner_loss(p, q, lam)
            fade = c.nlos_sigma_db * rng.normal(self.seed, "fading-nlos", tx, rx, seq)
        return c.tx_power_dbm - c.system_loss_db - loss + fade

    def _corner_loss(self, p, q, lam) -> float:
        """VirtualSource11p (Mangel et al. 2011). Infinite unless one corner joins the two streets."""
        best, lane = math.inf, 6.0
        for jx, jy in self.streets.junctions:
            a, b = (abs(p[0] - jx), abs(p[1] - jy)), (abs(q[0] - jx), abs(q[1] - jy))
            if a[1] < lane and b[0] < lane:
                dt, dr = a[0], b[1]
            elif a[0] < lane and b[1] < lane:
                dt, dr = a[1], b[0]
            else:
                continue
            dt, dr = max(dt, 1.0), max(dr, 1.0)
            far = dr * dr / self.cfg.nlos_break_m if dr > self.cfg.nlos_break_m else dr
            ratio = dt ** 0.957 / (self.streets.wall * self.streets.width) ** 0.81 * 4 * math.pi * far / lam
            best = min(best, 3.75 + 2.94 * self.cfg.suburban + 26.9 * math.log10(ratio))
        return best
