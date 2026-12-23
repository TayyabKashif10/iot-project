"""Digital map shared by all cars: lane paths, junction movements, right of way.

A car knows the static road layout (as any navigation unit does) but nothing
about who is on it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import sumolib

from v2v.geometry import wrap

STEP = 0.5  # m between stored path samples


class LanePath:
    """Arc-length parameterised polyline with linear extension at both ends."""

    def __init__(self, points):
        p = np.asarray(points, dtype=float)[:, :2]
        keep = np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 1e-6]
        p = p[keep]
        cum = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        self.length = float(cum[-1])
        n = max(2, int(math.ceil(self.length / STEP)) + 1)
        self.ds = self.length / (n - 1)
        s = np.linspace(0, self.length, n)
        self.x, self.y = np.interp(s, cum, p[:, 0]), np.interp(s, cum, p[:, 1])
        self._n = n

    def at(self, s):
        """Points at arc length ``s`` (array)."""
        u = np.asarray(s, dtype=float) / self.ds
        i = np.minimum(np.maximum(u.astype(np.intp), 0), self._n - 2)
        f = u - i                                      # outside [0, 1] beyond the ends
        x, y = self.x, self.y
        return x[i] + f * (x[i + 1] - x[i]), y[i] + f * (y[i + 1] - y[i])

    def body(self, front_s, length):
        """Centre and heading of a car whose front bumper is at ``front_s``."""
        fx, fy = self.at(front_s)
        bx, by = self.at(np.asarray(front_s) - length)
        return (fx + bx) / 2, (fy + by) / 2, np.arctan2(fy - by, fx - bx)

    def project(self, x: float, y: float, lo: float = -math.inf, hi: float = math.inf) -> tuple[float, float]:
        """Arc length and lateral distance of the closest path point."""
        i0 = max(0, int(lo / self.ds)) if lo > -math.inf else 0
        i1 = min(self._n, int(hi / self.ds) + 2) if hi < math.inf else self._n
        if i1 - i0 < 2:
            i0, i1 = max(0, min(i0, self._n - 2)), self._n
        i = i0 + int(np.argmin((self.x[i0:i1] - x) ** 2 + (self.y[i0:i1] - y) ** 2))
        best = (math.inf, 0.0)
        for j in (i - 1, i):
            if 0 <= j < self._n - 1:
                ux, uy = self.x[j + 1] - self.x[j], self.y[j + 1] - self.y[j]
                t = ((x - self.x[j]) * ux + (y - self.y[j]) * uy) / (ux * ux + uy * uy)
                t = min(max(t, 0.0 if j > 0 else -math.inf), 1.0 if j < self._n - 2 else math.inf)
                d = math.hypot(self.x[j] + t * ux - x, self.y[j] + t * uy - y)
                if d < best[0]:
                    best = (d, (j + t) * self.ds)
        return best[1], best[0]


@dataclass(frozen=True)
class Movement:
    """One way through a junction."""

    junction: str
    from_edge: str
    to_edge: str
    turn: str                  # "s", "l" or "r"
    priority: int              # of the approach road
    heading_in: float
    speed: float               # speed limit on the internal lane
    internal: tuple


@dataclass(frozen=True)
class Crossing:
    """A junction as met along a specific path."""

    movement: Movement
    entry: float               # stop line, arc length along the path
    exit: float


@dataclass
class Route:
    path: LanePath
    edges: tuple[str, ...]
    crossings: tuple[Crossing, ...]
    limits: tuple[tuple[float, float, float], ...]   # (from_s, to_s, speed limit)
    spans: dict[str, tuple[float, float]] = field(default_factory=dict)

    def next_crossing(self, s: float) -> Crossing | None:
        """The junction the car is in or approaching (until its front has left)."""
        for c in self.crossings:
            if s < c.exit:
                return c
        return None


@dataclass(frozen=True)
class Hypothesis:
    """A path another car might follow."""

    route: Route
    front_s: float
    movement: Movement | None
    in_junction: bool
    edge: str


def _heading(points) -> float:
    (x0, y0), (x1, y1) = points[-2][:2], points[-1][:2]
    return math.atan2(y1 - y0, x1 - x0)


class RoadMap:
    def __init__(self, net_file: str | Path):
        net = sumolib.net.readNet(str(net_file), withInternal=True)
        self.edges = {e.getID(): e for e in net.getEdges(withInternal=False)}
        self.shapes = {i: [p[:2] for p in e.getLanes()[0].getShape()] for i, e in self.edges.items()}
        self.movements: dict[tuple[str, str], Movement] = {}
        self.exits: dict[str, list[str]] = {i: [] for i in self.edges}
        for i, e in self.edges.items():
            for target, conns in e.getOutgoing().items():
                c = conns[0]
                pts, speed, via = [], e.getSpeed(), c.getViaLaneID()
                while via:
                    lane = net.getLane(via)
                    pts += [p[:2] for p in lane.getShape()]
                    speed = min(speed, lane.getSpeed())
                    nxt = lane.getOutgoing()
                    via = nxt[0].getViaLaneID() if nxt else ""
                d = c.getDirection().lower()
                self.movements[i, target.getID()] = Movement(
                    e.getToNode().getID(), i, target.getID(), d if d in "lr" else "s", e.getPriority(),
                    _heading(self.shapes[i]), speed, tuple(pts))
                self.exits[i].append(target.getID())
        self._hyp_cache: dict = {}
        self._route_cache: dict = {}

    def route(self, edges) -> Route:
        edges = tuple(edges)
        if edges in self._route_cache:
            return self._route_cache[edges]
        pts, crossings, limits, spans = list(self.shapes[edges[0]]), [], [], {}
        length = LanePath(pts).length
        spans[edges[0]] = (0.0, length)
        limits.append((0.0, length, self.edges[edges[0]].getSpeed()))
        for a, b in zip(edges, edges[1:]):
            m = self.movements[a, b]
            pts += list(m.internal) + list(self.shapes[b])
            inner = LanePath([self.shapes[a][-1], *m.internal, self.shapes[b][0]]).length
            crossings.append(Crossing(m, length, length + inner))
            limits.append((length, length + inner, m.speed))
            start = length + inner
            length = start + LanePath(self.shapes[b]).length
            spans[b] = (start, length)
            limits.append((start, length, self.edges[b].getSpeed()))
        r = Route(LanePath(pts), edges, tuple(crossings), tuple(limits), spans)
        self._route_cache[edges] = r
        return r

    @cached_property
    def _index(self):
        """Every lane sampled at ~1 m, for map matching."""
        xs, ys, hs, ids, names = [], [], [], [], []
        items = [((e,), None) for e in self.edges] + [(k, m) for k, m in self.movements.items()]
        for k, (key, m) in enumerate(items):
            pts = self.shapes[key[0]] if m is None else [self.shapes[key[0]][-1], *m.internal, self.shapes[key[1]][0]]
            p = LanePath(pts)
            s = np.linspace(0, p.length, max(2, int(p.length)))
            x, y = p.at(s)
            xs.append(x); ys.append(y); hs.append(np.arctan2(np.gradient(y), np.gradient(x)))
            ids.append(np.full(len(s), k)); names.append((key, m))
        return np.concatenate(xs), np.concatenate(ys), np.concatenate(hs), np.concatenate(ids), names

    def hypotheses(self, x: float, y: float, heading: float, length: float, turn: str = "?",
                   tolerance: float = 2.5) -> list[Hypothesis]:
        """Paths consistent with a car centred at (x, y); narrowed by a shared turn intent."""
        fx, fy = x + math.cos(heading) * length / 2, y + math.sin(heading) * length / 2
        key = (round(fx * 2), round(fy * 2), round(heading * 12), turn)
        lanes = self._hyp_cache.get(key)
        if lanes is None:
            # Match the centre of the cell, not this car: otherwise the first visitor would decide for all later runs.
            lanes = self._match(key[0] / 2, key[1] / 2, key[2] / 12, turn, tolerance)
            if len(self._hyp_cache) > 200_000:
                self._hyp_cache.clear()
            self._hyp_cache[key] = lanes
        out = []
        for edges, movement, inside, edge in lanes:
            r = self.route(edges)
            lo, hi = (r.crossings[0].entry, r.crossings[0].exit) if inside else r.spans[edge]
            s, _ = r.path.project(fx, fy, lo - 3, hi + 3)
            out.append(Hypothesis(r, s, movement, inside, edge))
        return out

    def _match(self, fx, fy, heading, turn, tolerance):
        X, Y, H, I, names = self._index
        near = np.flatnonzero((np.abs(X - fx) < tolerance + 1) & (np.abs(Y - fy) < tolerance + 1))
        near = near[np.abs(wrap(H[near] - heading)) < math.radians(40)]
        if len(near) == 0:
            return []
        d = np.hypot(X[near] - fx, Y[near] - fy)
        best: dict[int, float] = {}
        for i, dist in zip(I[near], d):
            best[i] = min(best.get(i, math.inf), dist)
        best = {i: v for i, v in best.items() if v <= tolerance}
        if not best:
            return []
        edges = [(v, names[i][0][0]) for i, v in best.items() if names[i][1] is None]
        inner = [(v, names[i]) for i, v in best.items() if names[i][1] is not None]
        closest = min(best.values())
        out = []
        if edges and min(edges)[0] <= closest + 0.3:
            e = min(edges)[1]
            options = [self.movements[e, t] for t in self.exits[e]]
            known = [m for m in options if m.turn == turn]
            for m in known or options:
                out.append(((e, m.to_edge), m, False, e))
            return out or [((e,), None, False, e)]
        known = [n for n in inner if n[1][1].turn == turn] or inner
        for v, (key, m) in known:
            if v <= closest + 1.0:
                out.append((key, m, True, key[0]))
        return out


def must_yield(me: Movement, other: Movement, me_inside: bool, other_inside: bool) -> bool:
    """Right of way, decided independently but consistently by both cars.

    Exactly one of ``must_yield(a, b)`` and ``must_yield(b, a)`` is true. Order:
    a car already in the junction goes first, then the major road, then left
    turns give way to oncoming traffic, then the car on the right goes first.
    """
    if me.junction != other.junction:
        return False
    if me_inside != other_inside:
        return other_inside
    if me.priority != other.priority:
        return me.priority < other.priority
    rel = float(wrap(other.heading_in - me.heading_in))
    if abs(rel) > math.radians(135):                         # oncoming
        if (me.turn == "l") != (other.turn == "l"):
            return me.turn == "l"
    elif abs(rel) > math.radians(45):
        return rel > 0                                       # heading left of mine = came from my right
    return (me.heading_in, me.turn) > (other.heading_in, other.turn)
