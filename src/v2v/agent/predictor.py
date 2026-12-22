"""Roll our car and every tracked car forward, and find what would collide.

For each tracked car and each path it might take, the predictor answers: if we
carry on as planned, when do we meet (TTC) and how close (minimum separation)?
And what is the gentlest braking that avoids it (required deceleration)?
Crossing, merging and following are all handled by the same computation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from v2v.agent.tracker import Track
from v2v.config import PolicyConfig
from v2v.geometry import sat_gap
from v2v.roadmap import Crossing, Hypothesis, RoadMap, Route, must_yield

LEVELS = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0])


@dataclass
class Threat:
    track: Track
    ttc: float                 # s until contact if we carry on; inf if none
    separation: float          # m, predicted minimum gap if we carry on
    required_decel: float      # gentlest sufficient braking; inf if none suffices
    must_yield: bool           # does the other car have right of way over us?
    leader: bool               # is it ahead of us on our own path?
    braking_helps: bool        # is full braking at least better than carrying on?


@dataclass
class EgoPlan:
    s: float
    v: float
    nominal: float             # acceleration we intend to use
    cruise: float
    floor: float               # speed at which intended slowing ends
    max_decel: float
    response: float            # s between command and deceleration
    length: float
    width: float


def _ramp1(v: float, a: float, limit: float, t: np.ndarray) -> np.ndarray:
    """Scalar-parameter version of :func:`_ramp`."""
    if abs(a) < 1e-9 or (limit - v) / a <= 0:
        return v * t
    t1 = (limit - v) / a
    tr = np.minimum(t, t1)
    return v * tr + a / 2 * tr * tr + limit * (t - tr)


def _ramp(v, a, limit, t):
    """Distance under acceleration ``a`` until speed reaches ``limit``, constant after."""
    v, a, limit = np.broadcast_arrays(np.asarray(v, float), np.asarray(a, float), np.asarray(limit, float))
    moving = np.abs(a) > 1e-9
    t1 = np.where(moving, (limit - v) / np.where(moving, a, 1.0), 0.0)
    t1 = np.maximum(t1, 0.0)[..., None]
    v, a = v[..., None], np.where(moving, a, 0.0)[..., None]
    tr = np.minimum(t, t1)
    end = np.where(moving[..., None], v + a * t1, v)
    return v * tr + a * tr * tr / 2 + end * (t - tr)


class Predictor:
    def __init__(self, cfg: PolicyConfig, roadmap: RoadMap, route: Route):
        self.cfg, self.map, self.route = cfg, roadmap, route
        self.t = np.arange(0.0, cfg.horizon + 1e-9, cfg.rollout_dt)

    def leader_position(self, h: Hypothesis, s: float) -> float | None:
        """Where the other car's front is along our own path, if it is on our path."""
        span = self.route.spans.get(h.edge)
        if h.in_junction:
            for c in self.route.crossings:
                if c.movement is h.movement:
                    return c.entry + h.front_s - h.route.crossings[0].entry
            return None
        return None if span is None else span[0] + h.front_s

    def assess(self, ego: EgoPlan, tracks: list[Track], tight: bool = False) -> tuple[list[Threat], tuple[float, float] | None]:
        """Threats, plus (gap, speed) of the nearest car ahead for normal following."""
        go = _ramp1(ego.v, ego.nominal, ego.cruise if ego.nominal > 0 else min(ego.floor, ego.v), self.t)
        gx, gy, gh = self.route.path.body(ego.s + go, ego.length)
        # Everything we could occupy lies along this stretch, so cars that cannot reach it are irrelevant.
        pad = ego.length / 2 + 1.0
        x0, x1, y0, y1 = gx.min() - pad, gx.max() + pad, gy.min() - pad, gy.max() + pad
        # Tight margins are for creeping past a stopped car, where stopping takes centimetres.
        c = self.cfg
        cross, side, cap = (0.4, 0.2, 0.2) if tight else (c.margin_cross, c.margin_lat, c.sigma_cap)
        mine: Crossing | None = self.route.next_crossing(ego.s)
        inside = mine is not None and ego.s > mine.entry
        ahead, cases = [], []
        if tight:                                 # speed noise is not motion
            tracks = [replace(tr, speed=0.0, accel=0.0) if tr.speed < 0.5 else tr for tr in tracks]
        for i, tr in enumerate(tracks):
            size = tr.length / 2 + 2.0 + self.cfg.margin_cross + min(self.cfg.sigma_gain * tr.sigma, self.cfg.sigma_cap)
            reach = (tr.speed + max(tr.accel, 0.0)) * self.cfg.horizon + size
            if max(x0 - tr.x, tr.x - x1, y0 - tr.y, tr.y - y1) > reach:
                continue
            hyps = self.map.hypotheses(tr.x, tr.y, tr.heading, tr.length, tr.turn)
            pos = [p for p in (self.leader_position(h, ego.s) for h in hyps) if p is not None]
            if pos:
                if pos[0] <= ego.s:
                    continue                          # behind us: their job, not ours
                ahead.append((pos[0], i))
                cases.append((i, None, pos[0], False))
                continue
            for h in hyps or [None]:
                give_way = bool(h and h.movement and mine and must_yield(mine.movement, h.movement, inside, h.in_junction))
                cases.append((i, h, None, give_way))
        lead = None
        if ahead:
            ahead.sort()
            p, i = ahead[0]
            lead = (p - tracks[i].length - ego.s, tracks[i].speed)
        if not cases:
            return [], lead

        # Cars queueing between us and a distant braking car need room to stop too.
        queue, room = {}, 0.0
        for p, i in ahead:
            queue[i] = room
            room += tracks[i].length + 1.0

        T = self.t
        X, Y, H, HL, HW, kept = [], [], [], [], [], []
        for case in cases:
            i, h, along, _ = case
            tr = tracks[i]
            if along is not None:
                s = along - queue[i] + self._travel(tr, None)
                x, y, hd = self.route.path.body(s, tr.length)
            elif h is not None:
                x, y, hd = h.route.path.body(h.front_s + self._travel(tr, h), tr.length)
            else:
                d = self._travel(tr, None)
                x, y = tr.x + d * math.cos(tr.heading), tr.y + d * math.sin(tr.heading)
                hd = np.full_like(d, tr.heading)
            margin = self.cfg.margin_long if along is not None else cross
            half = tr.length / 2 + margin + min(self.cfg.sigma_gain * tr.sigma, cap)
            if x.min() - half > x1 or x.max() + half < x0 or y.min() - half > y1 or y.max() + half < y0:
                continue
            kept.append(case)
            X.append(x); Y.append(y); H.append(hd); HL.append(half)
            HW.append(tr.width / 2 + side)
        cases = kept
        if not cases:
            return [], lead
        X, Y, H = np.array(X), np.array(Y), np.array(H)
        HL, HW = np.array(HL)[:, None], np.array(HW)[:, None]

        levels = np.r_[LEVELS[LEVELS < ego.max_decel - 0.3], ego.max_decel]
        lag = np.minimum(T, ego.response)
        brake = ego.v * lag + _ramp(np.full(len(levels), ego.v), -levels, 0.0, np.maximum(T - ego.response, 0.0))
        bx, by, bh = self.route.path.body(ego.s + brake, ego.length)
        ex, ey, eh = np.vstack([gx, bx]), np.vstack([gy, by]), np.vstack([gh, bh])
        gap = sat_gap(X[None] - ex[:, None], Y[None] - ey[:, None], eh[:, None], ego.length / 2, ego.width / 2,
                      H[None], HL[None], HW[None])                                    # (plans, cases, time)
        hit = (gap < 0).any(axis=2)
        closest = gap.min(axis=2)

        threats = []
        by_track: dict[int, list[int]] = {}
        for c, (i, *_) in enumerate(cases):
            by_track.setdefault(i, []).append(c)
        for i, cs in by_track.items():
            bad = [c for c in cs if hit[0, c]]
            sep = float(closest[0, cs].min()) + self.cfg.margin_long   # conservative for crossings
            if not bad:
                threats.append(Threat(tracks[i], math.inf, sep, 0.0, False, cases[cs[0]][2] is not None, True))
                continue
            clear = ~hit[1:][:, bad].any(axis=1)
            need = float(levels[np.argmax(clear)]) if clear.any() else math.inf
            ttc = min(float(T[np.argmax(gap[0, c] < 0)]) for c in bad)
            threats.append(Threat(tracks[i], ttc, sep, need, any(cases[c][3] for c in bad), cases[bad[0]][2] is not None,
                                  closest[-1, bad].min() >= closest[0, bad].min()))
        return threats, lead

    def _travel(self, tr: Track, h: Hypothesis | None) -> np.ndarray:
        """Distance the other car covers: keeps braking if braking, slows if it must turn."""
        a, limit = 0.0, tr.speed
        if tr.accel < -0.5:
            a, limit = tr.accel, 0.0
        elif tr.accel > 0.5:
            a, limit = tr.accel, tr.speed + tr.accel          # one more second of acceleration
        if h is not None and h.movement is not None and not h.in_junction and h.movement.speed < tr.speed:
            room = h.route.crossings[0].entry - h.front_s
            slow = -(tr.speed ** 2 - h.movement.speed ** 2) / (2 * max(room, 0.5))
            if a > slow - 1.5:                                 # consistent with slowing to turn, not to stop
                a, limit = max(slow, -8.0), h.movement.speed
        return _ramp1(tr.speed, a, limit, self.t)
