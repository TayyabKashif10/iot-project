"""Live view in sumo-gui: message links, sensor and radio range, car states, and a text log."""

from __future__ import annotations

import math
import time

from v2v.sim.runner import Runner
from v2v.viz.style import STATE, STATE_NAME, rgb

LINK_SECONDS = 0.15         # how long a delivered packet stays visible
NEAR = 70.0                 # m
PAINT = ["#ffffff", *STATE[1:]]


class Overlay:
    def __init__(self, log: bool = True, show_ranges: bool = True, screenshots: dict[float, str] | None = None,
                 packets: bool = False, delay_ms: int = 0):
        self.packets, self.pause = packets, delay_ms / 1000       # sumo-gui's own delay is not kept under TraCI
        self.due = 0.0
        self.log, self.show_ranges = log, show_ranges
        self.shots = dict(screenshots or {})
        self.drawn: list[str] = []
        self.read = 0                       # packet events consumed so far
        self.live: list = []                # (expires, event)
        self.states: dict[int, int] = {}
        self.wrecks: set[int] = set()
        self.ready = False
        self.zoomed: float | None = None

    def _camera(self, run: Runner, frame) -> None:
        gui, name = run.backend.api.gui, run.cfg.scenario.name
        view = gui.getIDList()[0]
        if not self.ready:
            gui.setSchema(view, "real world")
            half = {"intersection": 62, "traffic": 250, "braking": 70}[name]
            cx, cy = (150, 150) if name == "traffic" else (0, 0)
            if name != "braking":
                gui.setBoundary(view, cx - half, cy - half, cx + half, cy + half)
            self.ready = True
        if name == "braking" and frame:
            xs = [c["x"] for c in frame]
            mid, half = (min(xs) + max(xs)) / 2, max(45, (max(xs) - min(xs)) / 2 + 15)
            if self.zoomed is None:
                gui.setBoundary(view, mid - half, -half, mid + half, half)
                self.zoomed = half
            gui.setOffset(view, mid, 0)

    def _line(self, api, name, a, b, colour, width) -> None:
        n = math.hypot(b[0] - a[0], b[1] - a[1]) or 1.0              # sumo-gui does not draw two-point shapes
        ux, uy = -(b[1] - a[1]) / n * width, (b[0] - a[0]) / n * width
        quad = [(a[0] + ux, a[1] + uy), (b[0] + ux, b[1] + uy), (b[0] - ux, b[1] - uy), (a[0] - ux, a[1] - uy)]
        api.polygon.add(name, quad, (*rgb(colour), 230), True, "v2v", 200)
        self.drawn.append(name)

    def __call__(self, run: Runner, t: float, frame: list[dict]) -> None:
        now = time.perf_counter()
        if self.due > now:
            time.sleep(self.due - now)
        self.due = max(now, self.due) + self.pause
        api = run.backend.api
        if not any(abs(t - w) < 0.3 for w in self.shots):          # moving the view near a screenshot hangs sumo-gui
            self._camera(run, frame)
        for p in self.drawn:
            api.polygon.remove(p)
        self.drawn = []
        where = {c["id"]: (c["x"], c["y"]) for c in frame}
        events = run.channel.events or []
        for e in events[self.read:]:
            self.live.append((e.t + LINK_SECONDS, e))
            if self.log and self.packets:
                fate = f"arrives after {1000 * (e.arrives - e.t):.0f} ms" if e.arrives is not None else f"lost ({e.reason})"
                print(f"[{e.t:5.2f} s] packet {e.tx} -> {e.rx} {fate}")
        self.read = len(events)
        self.live = [(u, e) for u, e in self.live if u > t]
        reach = math.inf if len(where) <= 6 else NEAR              # in traffic, only links between nearby cars
        for k, (_, e) in enumerate(self.live):
            if e.tx in where and e.rx in where:
                if math.dist(where[e.tx], where[e.rx]) < reach:
                    a, b = where[e.tx], where[e.rx]
                    off = 0.6 if e.tx < e.rx else -0.6        # keep the two directions apart
                    n = math.hypot(b[0] - a[0], b[1] - a[1]) or 1
                    dx, dy = -(b[1] - a[1]) / n * off, (b[0] - a[0]) / n * off
                    self._line(api, f"msg{k}", (a[0] + dx, a[1] + dy), (b[0] + dx, b[1] + dy),
                               "#338ced" if e.arrives is not None else "#dc3c3d", 0.25)
        present = set(run.backend.present())                       # a cleared wreck is still in this frame
        for c in frame:
            colour = "#5b2d8c" if c["wreck"] else PAINT[c["state"]]
            if f"v{c['id']}" in present:
                api.vehicle.setColor(f"v{c['id']}", (*rgb(colour), 255))
            if self.show_ranges and len(frame) <= 2 and not self.shots:
                ring = [(c["x"] + run.cfg.sensor.range * math.cos(q / 24 * math.pi),
                         c["y"] + run.cfg.sensor.range * math.sin(q / 24 * math.pi)) for q in range(49)]
                api.polygon.add(f"range{c['id']}", ring, (*rgb("#8c8c8c"), 160), False, "sensor", 190, 0.2)
                self.drawn.append(f"range{c['id']}")
            self._report(t, c)
        for when in [w for w in self.shots if t >= w]:
            api.gui.screenshot(api.gui.getIDList()[0], self.shots.pop(when))

    def _report(self, t: float, c: dict) -> None:
        old = self.states.get(c["id"], 0)
        if self.log and c["state"] != old:
            why = ""
            if c["state"] and not c["source"]:
                why = " (scripted hazard)"
            elif c["state"]:
                via = {"v2v": "heard by radio, not visible", "local": "seen by own sensor",
                       "fused": "seen and heard"}.get(c["source"], c["source"])
                need = "full braking" if math.isinf(c["need"]) else f"{c['need']:.1f} m/s2 needed"
                why = f": contact in {c['ttc']:.1f} s, {need} ({via}, {1000 * c['age']:.0f} ms old)"
            print(f"[{t:5.2f} s] car {c['id']} at {c['v']:4.1f} m/s  {STATE_NAME[old]} -> {STATE_NAME[c['state']]}{why}")
        self.states[c["id"]] = c["state"]
        if self.log and c["wreck"] and c["id"] not in self.wrecks:
            self.wrecks.add(c["id"])
            print(f"[{t:5.2f} s] car {c['id']} CRASHED")
