"""Thin adapter over SUMO. ``libsumo`` for batches, ``traci`` + sumo-gui for demos."""

from __future__ import annotations

import contextlib
import io
import math
from pathlib import Path

import numpy as np

from v2v.sim.network import BIN, EXE, additional_file

_libsumo_running = False


class Backend:
    """SUMO moves cars along their routes at exactly the speeds we command."""

    def __init__(self, net: Path, dt: float, length: float, width: float, gui: bool = False,
                 use_traci: bool = False, buildings=(), delay_ms: int = 50):
        global _libsumo_running
        self.gui, self.is_traci = gui, gui or use_traci
        args = ["-n", str(net), "--step-length", str(dt), "--step-method.ballistic",
                "--collision.check-junctions", "--collision.action", "warn", "--collision.mingap-factor", "0",
                "--time-to-teleport", "-1", "--no-step-log", "--no-warnings", "--random", "false",
                "--default.speeddev", "0"]
        if gui:
            args += ["-a", str(additional_file(tuple(buildings))), "--delay", str(delay_ms), "--start",
                     "--quit-on-end", "--window-size", "1400,900"]
        if self.is_traci:
            import traci
            self.api = traci
            with contextlib.redirect_stdout(io.StringIO()):
                traci.start([str(BIN / f"sumo{'-gui' if gui else ''}{EXE}"), *args])
        else:
            import libsumo
            self.api = libsumo
            if _libsumo_running:
                libsumo.load(args)
            else:
                libsumo.start([str(BIN / f"sumo{EXE}"), *args])
                _libsumo_running = True
        self.api.vehicletype.copy("DEFAULT_VEHTYPE", "car")
        self.api.vehicletype.setLength("car", length)
        self.api.vehicletype.setWidth("car", width)
        self.api.vehicletype.setMinGap("car", 0.0)
        self.api.vehicletype.setMaxSpeed("car", 60.0)
        # SUMO refuses to insert cars it thinks are too close. These values only affect that check:
        # speeds come from us, and the runner verifies that every car really was inserted.
        self.api.vehicletype.setTau("car", 0.001)
        self.api.vehicletype.setDecel("car", 200.0)
        self.api.vehicletype.setEmergencyDecel("car", 200.0)
        self.api.vehicletype.setApparentDecel("car", 200.0)
        self.api.vehicletype.setImperfection("car", 0.0)
        self._n_routes = 0

    def add(self, vid: str, edges, front_s: float, speed: float) -> None:
        rid = f"r{self._n_routes}"
        self._n_routes += 1
        self.api.route.add(rid, list(edges))
        self.api.vehicle.add(vid, rid, typeID="car", departPos=f"{front_s:.4f}", departSpeed=f"{speed:.4f}")
        self.api.vehicle.setSpeedMode(vid, 96)        # SUMO enforces nothing: no yielding, no safe gaps
        self.api.vehicle.setLaneChangeMode(vid, 0)
        self.api.vehicle.setSpeed(vid, speed)

    def command(self, vid: str, speed: float) -> None:
        self.api.vehicle.setSpeed(vid, speed)

    def remove(self, vid: str) -> None:
        self.api.vehicle.remove(vid)

    def step(self) -> None:
        self.api.simulationStep()

    def present(self) -> list[str]:
        return list(self.api.vehicle.getIDList())

    def state(self, vid: str) -> tuple[float, float, float, float]:
        """Front bumper x, y, heading (rad, CCW from east) and speed."""
        v = self.api.vehicle
        x, y = v.getPosition(vid)
        return x, y, math.radians(90.0 - v.getAngle(vid)), v.getSpeed(vid)

    def sumo_collisions(self) -> set[tuple[str, str]]:
        return {tuple(sorted((c.collider, c.victim))) for c in self.api.simulation.getCollisions()}

    def close(self) -> None:
        if self.is_traci:                             # libsumo stays loaded for the next run
            with contextlib.suppress(Exception):
                self.api.close()


def buildings_array(buildings) -> np.ndarray:
    return np.array(buildings, dtype=float).reshape(-1, 5)
