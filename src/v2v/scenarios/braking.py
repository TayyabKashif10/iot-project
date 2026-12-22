"""S2: a line of cars; the first brakes hard, hidden from all but the second.

In a fraction of runs the leader only slows gently: any emergency response
there is a false alarm.
"""

from __future__ import annotations

import math
from functools import lru_cache

from v2v import rng
from v2v.config import Config
from v2v.roadmap import RoadMap
from v2v.scenarios.base import Scene, Spawn
from v2v.sim.network import RoadSpec, build_network

BRAKE_AT = 3.0
CRUISE_MARGIN = 1.2         # followers would like to go a little faster than the line does


@lru_cache(maxsize=1)
def _road():
    spec = RoadSpec({"a": (0, 0), "b": (2500, 0)}, {"ab": ("a", "b", 60.0, 1)})
    return spec, RoadMap(build_network(spec))


def build(cfg: Config) -> Scene:
    sc, g = cfg.scenario, rng.generator(cfg.seed, "braking")
    spec, roadmap = _road()
    u = g.random((sc.platoon + 1, 3))
    v = sc.speed * (1 - sc.speed_jitter + 2 * sc.speed_jitter * u[0, 0])
    mild = bool(u[0, 1] < sc.mild_fraction)

    def leader(t: float, speed: float) -> float | None:
        if t < BRAKE_AT:
            return 0.0
        if not mild:
            return -sc.lead_decel
        return -1.5 if t < BRAKE_AT + 2.0 else (1.0 if speed < v else 0.0)

    front = 600.0
    spawns = [Spawn(0.0, ("ab",), front, v, v, max(cfg.vehicle.max_decel, sc.lead_decel), script=leader)]
    share = math.sqrt(1 - CRUISE_MARGIN ** -4)
    for i in range(1, sc.platoon):
        gap = max(3.0, sc.headway * (0.7 + 0.6 * u[i, 0]) * v)
        front -= cfg.vehicle.length + gap
        # choose the IDM headway for which this gap is the steady state
        follow = max(0.0, (share * gap - cfg.policy.idm_gap) / v)
        spawns.append(Spawn(0.0, ("ab",), front, v, v * CRUISE_MARGIN,
                            cfg.vehicle.max_decel + cfg.scenario.decel_spread * (2 * u[i, 1] - 1),
                            follow_headway=follow))
    return Scene(spec, roadmap, spawns, duration=BRAKE_AT + (12.0 if mild else 25.0), hazard_t=BRAKE_AT,
                 settle_t=BRAKE_AT + 2.0, meta={"mild": mild, "va": float(v)})
