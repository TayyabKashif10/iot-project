"""S3: random traffic on a 3x3 grid of unsignalised junctions between buildings.

East-west streets have priority. Hazards are injected on a schedule fixed by
the seed: cars that stop suddenly, and drivers who fail to yield.
"""

from __future__ import annotations

from functools import lru_cache

from v2v import rng
from v2v.config import Config
from v2v.env.channel import Streets
from v2v.roadmap import RoadMap
from v2v.scenarios.base import Scene, Spawn
from v2v.sim.network import LANE_WIDTH, RoadSpec, build_network

N, SPACING = 3, 150.0


@lru_cache(maxsize=8)
def _road(setback: float, buildings: bool):
    nodes, edges = {}, {}
    for i in range(-1, N + 1):
        for k in range(-1, N + 1):
            if (0 <= i < N) or (0 <= k < N):
                nodes[f"{i + 1}{k + 1}"] = (i * SPACING, k * SPACING)
    for i in range(0, N + 2):
        for k in range(0, N + 2):
            for di, dk, pr in ((1, 0, 2), (0, 1, 1)):
                a, b = f"{i}{k}", f"{i + di}{k + dk}"
                inner = (1 <= k <= N) if di else (1 <= i <= N)
                if a in nodes and b in nodes and inner:
                    edges[f"{a}-{b}"], edges[f"{b}-{a}"] = (a, b, 30.0, pr), (b, a, 30.0, pr)
    half = (SPACING - 2 * (LANE_WIDTH + setback)) / 2
    boxes = tuple(((i - 0.5) * SPACING, (k - 0.5) * SPACING, 0.0, half, half)
                  for i in range(N + 1) for k in range(N + 1)) if buildings else ()
    spec = RoadSpec(nodes, edges, boxes)
    return spec, RoadMap(build_network(spec))


def _random_route(roadmap: RoadMap, entry: str, g) -> tuple[str, ...]:
    route = [entry]
    while roadmap.exits[route[-1]] and len(route) < 12:
        u, turns = g.random(), {roadmap.movements[route[-1], e].turn: e for e in roadmap.exits[route[-1]]}
        route.append(turns["s" if u < 0.6 else "l" if u < 0.8 else "r"])
    return tuple(route)


def build(cfg: Config) -> Scene:
    sc = cfg.scenario
    spec, roadmap = _road(sc.setback, sc.buildings)
    entries = sorted(e for e, (a, _, _, _) in spec.edges.items() if "0" in a or str(N + 1) in a)
    spawns = []
    for k, entry in enumerate(entries):
        g, t = rng.generator(cfg.seed, "traffic", k), 0.0
        while True:
            t += 1.5 + g.exponential(max(3600.0 / sc.flow - 1.5, 0.1))
            u = g.random(5)
            route = _random_route(roadmap, entry, g)
            missed = frozenset(i for i in range(len(route) - 1) if g.random() < sc.violation_prob)
            if t > sc.duration - 10:
                break
            v = sc.speed * (1 - sc.speed_jitter + 2 * sc.speed_jitter * u[0])
            stop = t + 5 + g.exponential(60.0 / sc.hazard_rate) if sc.hazard_rate > 0 else float("inf")

            def script(now: float, speed: float, stop=stop) -> float | None:
                return -7.0 if stop <= now < stop + 2.5 else None

            spawns.append(Spawn(t, route, 6.0, v, v, cfg.vehicle.max_decel + sc.decel_spread * (2 * u[1] - 1),
                                script=script, distracted_at=missed))
    spawns.sort(key=lambda s: s.t)
    js = tuple((i * SPACING, k * SPACING) for i in range(N) for k in range(N))
    return Scene(spec, roadmap, spawns, sc.duration,
                 streets=Streets(js, 2 * (LANE_WIDTH + sc.setback), LANE_WIDTH / 2 + sc.setback),
                 meta={"planned": len(spawns)})
