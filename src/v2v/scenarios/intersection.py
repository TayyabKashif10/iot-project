"""S1: two cars approach a junction whose corners are built up.

Car A drives straight through on the major road. Car B comes from the side and
either gives way properly (cooperative) or fails to (violator). The arrival
offset is uniform, so runs include crashes, near misses and safe passes.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from v2v import rng
from v2v.agent.driver import cruise_accel
from v2v.config import Config
from v2v.env.channel import Streets
from v2v.roadmap import RoadMap, Route
from v2v.scenarios.base import Scene, Spawn
from v2v.sim.network import LANE_WIDTH, RoadSpec, build_network

ARM = 320.0
BLOCK = 60.0       # building size


@lru_cache(maxsize=64)
def _road(setback: float, buildings: bool) -> tuple[RoadSpec, RoadMap]:
    nodes = {"c": (0, 0), "w": (-ARM, 0), "e": (ARM, 0), "s": (0, -ARM), "n": (0, ARM)}
    edges = {}
    for a in "wesn":
        p = 2 if a in "we" else 1
        edges[f"{a}c"], edges[f"c{a}"] = (a, "c", 40.0, p), ("c", a, 40.0, p)
    q = LANE_WIDTH + setback + BLOCK / 2
    boxes = tuple((sx * q, sy * q, 0.0, BLOCK / 2, BLOCK / 2) for sx in (-1, 1) for sy in (-1, 1)) if buildings else ()
    spec = RoadSpec(nodes, edges, boxes)
    return spec, RoadMap(build_network(spec))


def conflict_point(a: Route, b: Route) -> tuple[float, float]:
    """Arc lengths at which two paths first meet inside the junction."""
    sa = np.arange(a.crossings[0].entry, a.crossings[0].exit + 4, 0.25)
    sb = np.arange(b.crossings[0].entry, b.crossings[0].exit + 4, 0.25)
    (ax, ay), (bx, by) = a.path.at(sa), b.path.at(sb)
    d = np.hypot(ax[:, None] - bx[None], ay[:, None] - by[None])
    rows = np.flatnonzero(d.min(axis=1) <= d.min() + 0.3)
    return float(sa[rows[0]]), float(sb[np.argmin(d[rows[0]])])


def start_before(route: Route, target_s: float, lead: float, cruise: float, cfg: Config) -> tuple[float, float]:
    """Where, and how fast, a car must start to reach ``target_s`` after ``lead`` seconds."""
    s, v, trail = 6.0, cruise, []
    while s < target_s:
        trail.append((s, v))
        a = cruise_accel(route, s, v, cruise, cfg.vehicle.max_accel, cfg.vehicle.comfort_decel)
        w = max(0.5, v + a * cfg.dt)
        s, v = s + (v + w) / 2 * cfg.dt, w
    k = len(trail) - round(lead / cfg.dt)
    if k < 0:
        raise ValueError("approach road too short for this speed and lead-in")
    return trail[k]


def build(cfg: Config) -> Scene:
    sc, g = cfg.scenario, rng.generator(cfg.seed, "intersection")
    spec, roadmap = _road(sc.setback, sc.buildings)
    u = [float(q) for q in g.random(8)]                                   # fixed draw order: settings never shift the noise
    j = sc.speed_jitter
    va, vb = sc.speed * (1 - j + 2 * j * u[0]), sc.speed * (1 - j + 2 * j * u[1])
    offset = sc.offset_range * (2 * u[2] - 1)
    side = "s" if u[3] < 0.5 else "n"
    violator = {"mixed": u[4] < 0.5, "violator": True, "cooperative": False}[sc.other]
    turn = "s" if sc.maneuvers == "straight" or u[5] < 0.6 else ("l" if u[5] < 0.8 else "r")
    exits = {"s": {"s": "n", "l": "w", "r": "e"}, "n": {"s": "s", "l": "e", "r": "w"}}
    a, b = ("wc", "ce"), (f"{side}c", f"c{exits[side][turn]}")
    ra, rb = roadmap.route(a), roadmap.route(b)
    pa, pb = conflict_point(ra, rb)
    sa, wa = start_before(ra, pa, sc.lead_in, va, cfg)
    sb, wb = start_before(rb, pb, sc.lead_in + offset, vb, cfg)
    d = cfg.vehicle.max_decel
    return Scene(spec, roadmap,
                 [Spawn(0.0, a, sa, wa, va, d), Spawn(0.0, b, sb, wb, vb, d, compliant=not violator)],
                 duration=sc.lead_in + 22.0,
                 streets=Streets(((0.0, 0.0),), 2 * (LANE_WIDTH + sc.setback), LANE_WIDTH / 2 + sc.setback),
                 meta={"offset": offset, "violator": bool(violator), "turn": turn, "side": side, "va": va, "vb": vb})
