"""What a scenario hands to the runner."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from v2v.env.channel import Streets
from v2v.roadmap import RoadMap
from v2v.sim.network import RoadSpec


@dataclass
class Spawn:
    t: float
    edges: tuple[str, ...]
    front_s: float
    speed: float
    cruise: float
    max_decel: float
    compliant: bool = True                    # False: never yields or avoids (inattentive)
    follow_headway: float | None = None       # overrides the policy's following headway
    script: Callable[[float, float], float | None] | None = None   # (t, v) -> forced acceleration
    distracted_at: frozenset[int] = frozenset()   # junction indices this driver fails to yield at


@dataclass
class Scene:
    spec: RoadSpec
    map: RoadMap
    spawns: list[Spawn]
    duration: float
    streets: Streets = Streets()
    hazard_t: float | None = None             # when the hazard begins, if scripted
    settle_t: float | None = None             # earliest time the run may end once all is quiet
    meta: dict = field(default_factory=dict)
