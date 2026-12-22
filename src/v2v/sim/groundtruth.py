"""What really happened: collisions and separations from true vehicle outlines."""

from __future__ import annotations

import math
from dataclasses import dataclass

from v2v.geometry import Box, box_distance, overlap


@dataclass
class Collision:
    t: float
    a: str
    b: str
    impact_speed: float          # magnitude of relative velocity


class GroundTruth:
    def __init__(self):
        self.collisions: list[Collision] = []
        self._pairs: set[tuple[str, str]] = set()
        self.min_distance: dict[tuple[str, str], float] = {}

    def update(self, t: float, boxes: dict[str, Box], speeds: dict[str, float]) -> list[Collision]:
        """Check all close pairs; returns collisions that began in this step."""
        new = []
        ids = sorted(boxes)
        for i, a in enumerate(ids):
            A = boxes[a]
            for b in ids[i + 1:]:
                B = boxes[b]
                key = (a, b)
                best = self.min_distance.get(key, math.inf)
                centre = math.hypot(A[0] - B[0], A[1] - B[1])
                if centre - math.hypot(A[3], A[4]) - math.hypot(B[3], B[4]) > min(best, 30.0):
                    continue
                self.min_distance[key] = min(best, box_distance(A, B))
                if key not in self._pairs and overlap(A, B):
                    self._pairs.add(key)
                    va, vb = speeds[a], speeds[b]
                    rel = math.hypot(va * math.cos(A[2]) - vb * math.cos(B[2]),
                                     va * math.sin(A[2]) - vb * math.sin(B[2]))
                    new.append(Collision(t, a, b, rel))
        self.collisions += new
        return new
