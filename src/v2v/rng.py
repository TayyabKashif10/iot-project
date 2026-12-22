"""Keyed ("counter-based") randomness.

Every draw is a pure function of ``(seed, purpose, *keys)``. Nothing depends on
the order in which vehicles are visited or on how many draws happened before,
so experiment arms that share a seed share *exactly* the same noise. A packet
with uniform draw ``u`` is lost iff ``u < p``: packets lost at p=0.1 are a
subset of those lost at p=0.3 (common random numbers).
"""

from __future__ import annotations

import hashlib
import math
import struct

import numpy as np

_TWO64 = float(1 << 64)


def _digest(seed: int, purpose: str, keys: tuple[int, ...]) -> bytes:
    h = hashlib.blake2b(purpose.encode(), digest_size=16)
    h.update(struct.pack(f"<{len(keys) + 1}q", seed, *keys))
    return h.digest()


def uniform(seed: int, purpose: str, *keys: int) -> float:
    """One draw in [0, 1)."""
    return int.from_bytes(_digest(seed, purpose, keys)[:8], "little") / _TWO64


def normal2(seed: int, purpose: str, *keys: int) -> tuple[float, float]:
    """Two independent standard normal draws (Box-Muller)."""
    d = _digest(seed, purpose, keys)
    u1 = (int.from_bytes(d[:8], "little") + 1) / (_TWO64 + 1)
    u2 = int.from_bytes(d[8:], "little") / _TWO64
    r = math.sqrt(-2.0 * math.log(u1))
    return r * math.cos(2 * math.pi * u2), r * math.sin(2 * math.pi * u2)


def normal(seed: int, purpose: str, *keys: int) -> float:
    return normal2(seed, purpose, *keys)[0]


def generator(seed: int, purpose: str, *keys: int) -> np.random.Generator:
    """A NumPy generator for scenario sampling."""
    return np.random.default_rng(int.from_bytes(_digest(seed, purpose, keys), "little"))
