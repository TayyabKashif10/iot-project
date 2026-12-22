"""Side-by-side video from recorded runs: same seed, different information."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import Circle, Polygon

from v2v.config import Config
from v2v.geometry import corners
from v2v.sim.runner import Result, simulate
from v2v.viz.style import ARM_NAME, INK, MUTED, STATE, STATE_NAME

SPEEDUP_FPS = 20            # one frame per 0.05 s of simulated time = real time
WRECK = "#5b2d8c"
PAINT = ["#ffffff", *STATE[1:]]       # cruising cars must stand out from the grey road
START = {"intersection": 2.5, "traffic": 5.0, "braking": 0.0}   # s; before this the view is empty
LINK_RANGE = 90.0           # m; in traffic only links between nearby cars are drawn


class Panel:
    def __init__(self, ax, res: Result, title: str):
        self.ax, self.res, self.name = ax, res, res.config.scenario.name
        self.frames = {round(t, 3): f for t, f in res.trace}
        self.times = sorted(self.frames)
        self.crash = res.truth.collisions[0] if res.truth.collisions else None
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_facecolor("#f3f4f2")
        for s in ax.spines.values():
            s.set_color("#cccccc")
        ax.set_title(title, loc="left", fontsize=17, color=INK, pad=12, fontweight="bold")
        for b in res.scene.spec.buildings:
            ax.add_patch(Polygon(corners(b), fc="#c9ccd1", ec="#b1b5bb", lw=1, zorder=4))
        m = res.scene.map
        roads = [s for s in m.shapes.values()] + [list(k.internal) for k in m.movements.values() if len(k.internal) > 1]
        self.roads = LineCollection(roads, colors="#878c93", zorder=1, capstyle="round")
        ax.add_collection(self.roads)
        self.ok = ax.add_collection(LineCollection([], colors="#257de0", linewidths=1.0 if self.name == "traffic" else 2.2, alpha=0.8, zorder=8))
        self.lost = ax.add_collection(LineCollection([], colors="#dc3c3d", linewidths=1.6, linestyles=":", zorder=8))
        self.cars = ax.add_collection(PolyCollection([], edgecolors="#30343a", linewidths=0.9, zorder=6))
        self.labels = [ax.text(0, 0, "", fontsize=12, color=INK, zorder=9, ha="center", va="center", fontweight="bold", clip_on=True,
                               bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5)) for _ in range(6)]
        self.rings = [ax.add_patch(Circle((0, 0), 1, fill=False, ec="#9a9a9a", lw=1, ls="--", zorder=5, visible=False))
                      for _ in range(2)]
        self.boom = ax.plot([], [], marker=(8, 1, 0), ms=38, mfc="none", mec="#dc3c3d", mew=3, zorder=10)[0]
        self.text = ax.text(0.0, -0.025, "", transform=ax.transAxes, va="top", fontsize=12.5, color=INK, linespacing=1.55)
        half = {"intersection": 72, "traffic": 235, "braking": 0}[self.name]
        if self.name != "braking":
            c = 150 if self.name == "traffic" else 0
            ax.set_xlim(c - half, c + half); ax.set_ylim(c - half, c + half)
            self._widths(2 * half)

    def _widths(self, span):
        points = self.ax.get_window_extent().width * 72 / self.ax.figure.dpi
        self.roads.set_linewidths(3.2 * points / span)

    def draw(self, t: float) -> None:
        last = self.times[-1]
        now = min(self.times, key=lambda q: abs(q - min(t, last)))
        frame = self.frames[now]
        where = {c["id"]: (c["x"], c["y"]) for c in frame}
        if self.name == "braking" and frame:
            xs = [c["x"] for c in frame]
            mid, half = (max(xs) + min(xs)) / 2, max(60, (max(xs) - min(xs)) / 2 + 12)
            self.ax.set_xlim(mid - half, mid + half)
            box = self.ax.get_window_extent()
            h = half * box.height / box.width
            self.ax.set_ylim(-1.6 - h, -1.6 + h)
            self._widths(2 * half)
        big = 2.0 if self.name == "traffic" else 1.0
        self.cars.set_verts([corners((c["x"], c["y"], c["h"], 2.4 * big, 0.9 * big)) for c in frame])
        self.cars.set_facecolors([WRECK if c["wreck"] else PAINT[c["state"]] for c in frame])
        few = self.name != "traffic"
        for k, lab in enumerate(self.labels):
            show = few and k < len(frame)
            lab.set_visible(show)
            if show:
                c = frame[k]
                dx, dy = (0, 4.2) if self.name == "braking" else (-4.6 * math.sin(c["h"]), 4.6 * math.cos(c["h"]))
                lab.set_position((c["x"] - dx if self.name != "braking" else c["x"], c["y"] - dy if self.name != "braking" else c["y"] + dy))
                lab.set_text("AB"[c["id"]] if self.name == "intersection" else str(c["id"] + 1))
        ok, lost = [], []
        if t <= last:
            for e in self.res.packets or []:
                if now - 0.12 < e.t <= now and e.tx in where and e.rx in where and (
                        few or math.dist(where[e.tx], where[e.rx]) < LINK_RANGE):
                    (ok if e.arrives is not None else lost).append([where[e.tx], where[e.rx]])
        self.ok.set_segments(ok); self.lost.set_segments(lost)
        if self.name == "intersection":
            for r, c in zip(self.rings, frame):
                r.set_visible(False)
        hit = self.crash and now >= self.crash.t
        if hit and self.crash.a in where:
            p, q = where[self.crash.a], where.get(self.crash.b, where[self.crash.a])
            self.boom.set_data([(p[0] + q[0]) / 2], [(p[1] + q[1]) / 2])
        self.text.set_text(self._status(now, frame, few, hit))

    def _status(self, now, frame, few, hit) -> str:
        lines = []
        if self.name == "intersection":
            for c in frame:
                who = f"Car {'AB'[c['id']]}  {c['v'] * 3.6:3.0f} km/h  "
                if c["wreck"]:
                    lines.append(who + "crashed")
                elif not c["compliant"]:
                    lines.append(who + "driver not paying attention")
                elif c["state"]:
                    via = {"v2v": "radio only", "local": "seen by sensor", "fused": "seen and heard"}.get(c["source"], "")
                    ttc = f", contact in {c['ttc']:.1f} s" if math.isfinite(c["ttc"]) else ""
                    age = f", {1000 * c['age']:.0f} ms old" if c["source"] == "v2v" else ""
                    lines.append(who + f"{STATE_NAME[c['state']]}{ttc} ({via}{age})")
                else:
                    lines.append(who + "cruising")
        else:
            n = [sum(c["state"] == k and not c["wreck"] for c in frame) for k in range(4)]
            lines.append("   ".join(f"{STATE_NAME[k]}: {n[k]}" for k in range(4)))
        done = sum(1 for c in self.res.truth.collisions if c.t <= now)
        lines.append(f"Collisions: {done}" if self.name != "intersection" else ("COLLISION" if hit else "No collision"))
        return "\n".join(lines)


def compare(cfg: Config, arms=("local", "v2v"), out: Path = Path("results/videos/compare.mp4"), fps: int = SPEEDUP_FPS,
            stills: list[float] | None = None) -> list[Result]:
    """Run the arms on the same seed and render them next to each other. ``cfg`` maps arm -> Config or is shared."""
    configs = cfg if isinstance(cfg, dict) else {a: cfg.with_({"arm": a}) for a in arms}
    runs = [simulate(configs[a], trace=True) for a in arms]
    wide = runs[0].config.scenario.name == "braking"
    fig, axes = plt.subplots(len(arms) if wide else 1, 1 if wide else len(arms), figsize=(19.2, 10.8), dpi=100, squeeze=False)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.10 if wide else 0.14, wspace=0.04, hspace=0.55)
    c = runs[0].config
    fig.text(0.02, 0.965, f"{c.scenario.name.capitalize()} scenario, seed {c.seed}: identical traffic, different information",
             fontsize=20, color=INK)
    clock = fig.text(0.98, 0.965, "", fontsize=20, color=INK, ha="right", family="monospace")
    fig.text(0.98, 0.012, "blue line: packet delivered    red dotted line: packet lost    car colour: "
             "white cruising, yellow warning, orange braking, red emergency, purple crashed", fontsize=12, color=MUTED, ha="right")
    fig.canvas.draw()
    panels = [Panel(ax, r, ARM_NAME[a]) for ax, r, a in zip(axes.flat, runs, arms)]
    end = max(p.times[-1] for p in panels) + 1.5
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def show(t):
        for p in panels:
            p.draw(t)
        clock.set_text(f"t = {t:5.2f} s")

    if stills is not None:
        for t in stills:
            show(t)
            fig.savefig(out.with_name(f"{out.stem}_{t:.1f}s.png"))
    else:
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "1920x1080",
                               "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                               "-preset", "veryfast", str(out)], stdin=subprocess.PIPE)
        for k in range(int(START[c.scenario.name] * fps), int(end * fps)):
            show(k / fps)
            fig.canvas.draw()
            ff.stdin.write(fig.canvas.buffer_rgba())
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("ffmpeg failed")
    plt.close(fig)
    return runs
