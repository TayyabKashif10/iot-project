"""Oriented boxes, separations and line-of-sight tests.

A box is ``(x, y, heading, half_length, half_width)``: centre position, heading
in radians counter-clockwise from +x, and half extents. Vehicles and buildings
are both boxes, so a single ray test covers both kinds of occluder.
"""

from __future__ import annotations

import math

import numpy as np

Box = tuple[float, float, float, float, float]


def wrap(angle):
    """Wrap to (-pi, pi]; works for floats and arrays."""
    return -((-angle + math.pi) % (2 * math.pi) - math.pi)


def corners(box: Box) -> list[tuple[float, float]]:
    x, y, h, hl, hw = box
    c, s = math.cos(h), math.sin(h)
    return [(x + a * c - b * s, y + a * s + b * c)
            for a, b in ((hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw))]


def sat_gap(dx, dy, h1, hl1, hw1, h2, hl2, hw2):
    """Largest separating-axis gap between two boxes (vectorised).

    Negative iff the boxes overlap. When positive it is a lower bound on the
    true distance and equals it whenever an edge faces the other box, so using
    it in the predictor is conservative.
    """
    c1, s1, c2, s2 = np.cos(h1), np.sin(h1), np.cos(h2), np.sin(h2)
    cr = np.abs(c1 * c2 + s1 * s2)
    sr = np.abs(s1 * c2 - c1 * s2)
    g1 = np.abs(dx * c1 + dy * s1) - (hl1 + hl2 * cr + hw2 * sr)
    g2 = np.abs(-dx * s1 + dy * c1) - (hw1 + hl2 * sr + hw2 * cr)
    g3 = np.abs(dx * c2 + dy * s2) - (hl2 + hl1 * cr + hw1 * sr)
    g4 = np.abs(-dx * s2 + dy * c2) - (hw2 + hl1 * sr + hw1 * cr)
    return np.maximum(np.maximum(g1, g2), np.maximum(g3, g4))


def _point_box_distance(px: float, py: float, box: Box) -> float:
    x, y, h, hl, hw = box
    c, s = math.cos(h), math.sin(h)
    dx, dy = px - x, py - y
    a = max(abs(dx * c + dy * s) - hl, 0.0)
    b = max(abs(-dx * s + dy * c) - hw, 0.0)
    return math.hypot(a, b)


def overlap(a: Box, b: Box) -> bool:
    return bool(sat_gap(b[0] - a[0], b[1] - a[1], a[2], a[3], a[4], b[2], b[3], b[4]) < 0)


def box_distance(a: Box, b: Box) -> float:
    """Exact distance between outlines; 0 if they overlap.

    For disjoint convex polygons the closest pair always includes a vertex.
    """
    if overlap(a, b):
        return 0.0
    return min(min(_point_box_distance(px, py, b) for px, py in corners(a)),
               min(_point_box_distance(px, py, a) for px, py in corners(b)))


def segments_blocked(p, targets: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """For each target point: is the segment ``p -> target`` cut by any box?

    ``targets`` is (T, 2), ``boxes`` is (B, 5); returns (T,) booleans. Uses the
    slab test in each box's own frame.
    """
    if len(boxes) == 0:
        return np.zeros(len(targets), dtype=bool)
    c, s = np.cos(boxes[:, 2]), np.sin(boxes[:, 2])
    ox, oy = p[0] - boxes[:, 0], p[1] - boxes[:, 1]
    lx, ly = ox * c + oy * s, -ox * s + oy * c                     # (B,)
    d = targets - np.asarray(p, dtype=float)                       # (T, 2)
    ux = d[:, :1] * c + d[:, 1:] * s                               # (T, B)
    uy = -d[:, :1] * s + d[:, 1:] * c
    ux = np.where(np.abs(ux) < 1e-12, 1e-12, ux)
    uy = np.where(np.abs(uy) < 1e-12, 1e-12, uy)
    ax, bx = (-boxes[:, 3] - lx) / ux, (boxes[:, 3] - lx) / ux
    ay, by = (-boxes[:, 4] - ly) / uy, (boxes[:, 4] - ly) / uy
    near = np.maximum(np.minimum(ax, bx), np.minimum(ay, by))
    far = np.minimum(np.maximum(ax, bx), np.maximum(ay, by))
    return ((near < far) & (far > 0) & (near < 1)).any(axis=1)


def visible_fraction(p, target: Box, boxes: np.ndarray) -> float:
    """Fraction of the target's centre and corners visible from ``p``."""
    x, y, h, hl, hw = target
    shrunk = corners((x, y, h, hl * 0.95, hw * 0.95))
    pts = np.array([(x, y), *shrunk])
    return 1.0 - float(segments_blocked(p, pts, boxes).mean())
