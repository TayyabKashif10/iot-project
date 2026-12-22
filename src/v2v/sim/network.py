"""Road networks, built with netconvert and cached under ``build/nets``."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import sumo

from v2v.geometry import Box

LANE_WIDTH = 3.2
BIN = Path(sumo.SUMO_HOME) / "bin"
EXE = ".exe" if sys.platform == "win32" else ""
CACHE = Path(__file__).resolve().parents[3] / "build" / "nets"


@dataclass(frozen=True)
class RoadSpec:
    """Nodes ``id -> (x, y)`` and one-lane directed edges ``id -> (from, to, speed, priority)``."""

    nodes: dict[str, tuple[float, float]]
    edges: dict[str, tuple[str, str, float, int]]
    buildings: tuple[Box, ...] = ()


def build_network(spec: RoadSpec) -> Path:
    nodes = "".join(f'<node id="{i}" x="{x}" y="{y}" type="priority"/>' for i, (x, y) in spec.nodes.items())
    edges = "".join(
        f'<edge id="{i}" from="{a}" to="{b}" numLanes="1" speed="{v}" priority="{p}" width="{LANE_WIDTH}"/>'
        for i, (a, b, v, p) in spec.edges.items())
    nod, edg = f"<nodes>{nodes}</nodes>", f"<edges>{edges}</edges>"
    flags = ["--no-turnarounds", "true", "--offset.disable-normalization", "true", "--junctions.corner-detail", "5",
             "--junctions.limit-turn-speed", "3.5"]
    key = hashlib.sha256("|".join([nod, edg, *flags]).encode()).hexdigest()[:16]
    out = CACHE / f"{key}.net.xml"
    if out.exists():
        return out
    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        d = Path(tmp)
        (d / "a.nod.xml").write_text(nod)
        (d / "a.edg.xml").write_text(edg)
        subprocess.run([str(BIN / f"netconvert{EXE}"), "-n", str(d / "a.nod.xml"), "-e", str(d / "a.edg.xml"),
                        *flags, "-o", str(d / "o.net.xml")], check=True, capture_output=True)
        try:
            os.replace(d / "o.net.xml", out)       # atomic; safe with parallel workers
        except PermissionError:
            if not out.exists():
                raise
    return out


def additional_file(buildings: tuple[Box, ...]) -> Path:
    """Building polygons for sumo-gui."""
    from v2v.geometry import corners
    polys = "".join(
        f'<poly id="building{i}" type="building" color="120,120,130" fill="1" layer="5" shape="'
        + " ".join(f"{x:.2f},{y:.2f}" for x, y in corners(b)) + '"/>' for i, b in enumerate(buildings))
    text = f"<additional>{polys}</additional>"
    out = CACHE / f"{hashlib.sha256(text.encode()).hexdigest()[:16]}.add.xml"
    CACHE.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        out.write_text(text)
    return out
