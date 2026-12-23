"""Figures, tables and quotable numbers from stored results."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from v2v.experiments import RESULTS, available
from v2v.metrics.stats import bootstrap, holm, mcnemar, ratio_bootstrap, wilson
from v2v.viz.style import ARM, ARM_NAME, GRID, INK, MUTED, RAMP

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True, "axes.titlesize": 9.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "legend.frameon": False, "legend.fontsize": 8.5, "figure.dpi": 150, "savefig.dpi": 200,
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "pdf.fonttype": 42})
CMAP = LinearSegmentedColormap.from_list("blue", RAMP)
STEPS = ["#84b9f3", "#338ced", "#1757ac", "#0e3d7e"]        # ordered steps of one hue


class Analysis:
    def __init__(self, tier: str):
        self.dir = RESULTS / tier
        self.out = self.dir / "figures"
        self.out.mkdir(parents=True, exist_ok=True)
        self.numbers: dict[str, str] = {}
        self.tables: dict[str, pd.DataFrame] = {}

    # -- helpers ----------------------------------------------------------------
    def data(self, exp: str, block: str | None = None) -> pd.DataFrame:
        df = pd.read_parquet(self.dir / f"{exp}.parquet")
        return df if block is None else df[df.block == block]

    def save(self, fig, name: str, columns: int = 3) -> None:
        if not any(a.get_legend() for a in fig.axes):              # one legend below the panels, clear of the data
            found = {}
            for a in fig.axes:
                for h, n in zip(*a.get_legend_handles_labels()):
                    found.setdefault(n, h)
            if found:
                fig.legend(found.values(), found.keys(), loc="upper center", bbox_to_anchor=(0.5, -0.06),
                           ncol=min(columns, len(found)), handlelength=2.6)
        fig.savefig(self.out / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(self.out / f"{name}.png", bbox_inches="tight")
        plt.close(fig)

    def note(self, key: str, value, fmt: str = "{}") -> None:
        self.numbers[key] = fmt.format(value)

    def rate(self, key: str, k: int, n: int) -> tuple[float, float, float]:
        """Record a rate with its interval as percentages."""
        p, lo, hi = wilson(k, n)
        self.note(key, 100 * p, "{:.1f}")
        self.note(f"{key}-ci", f"{100 * lo:.1f} to {100 * hi:.1f}")
        self.note(f"{key}-k", k); self.note(f"{key}-n", n)
        return p, lo, hi

    @staticmethod
    def real(df):
        """Runs in which somebody crashes unless somebody reacts."""
        return df[df.hazard.astype(bool)]

    def curve(self, ax, df, x, colour, label, metric="crashed", positions=None, ls="-", marker="o", record=None):
        """Percentage of runs with ``metric`` against ``x``, with 95% intervals."""
        xs, ps, lo, hi = [], [], [], []
        for k, (v, g) in enumerate(df.groupby(x, sort=True)):
            p, a, b = wilson(int(g[metric].sum()), len(g))
            if record:
                self.rate(f"{record}-{v}", int(g[metric].sum()), len(g))
            xs.append(v if positions is None else positions[v]); ps.append(100 * p); lo.append(100 * a); hi.append(100 * b)
        order = np.argsort(xs)
        xs, ps, lo, hi = (np.array(q)[order] for q in (xs, ps, lo, hi))
        ax.fill_between(xs, lo, hi, color=colour, alpha=0.12, lw=0)
        ax.plot(xs, ps, color=colour, ls=ls, marker=marker, ms=5.5, mec="white", mew=1, label=label, clip_on=False, zorder=3)
        return dict(zip(xs, ps))

    def reference(self, ax, df, label="Local sensing only", metric="crashed", record=None):
        """A dashed line for an arm that does not depend on the x axis."""
        k, n = int(df[metric].sum()), len(df)
        p, lo, hi = self.rate(record, k, n) if record else wilson(k, n)
        ax.axhspan(100 * lo, 100 * hi, color=ARM["local"], alpha=0.10, lw=0)
        ax.axhline(100 * p, color=ARM["local"], lw=1.6, ls=(0, (5, 3)), label=label)
        return 100 * p

    @staticmethod
    def percent(ax, label="Crashes that still happen (%)", top=105):
        ax.set_ylim(0, top); ax.set_ylabel(label)

    # -- E0 -----------------------------------------------------------------------
    def e0(self):
        d = json.loads((self.dir / "E0.json").read_text())
        fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.4), gridspec_kw={"wspace": 0.42})
        s = pd.DataFrame(d["stopping"])
        ax[0].plot(s.speed, s.theory, color=MUTED, lw=1.5, ls=(0, (5, 3)), label="Theory")
        ax[0].plot(s.speed, s.simulated, "o", color=ARM["v2v"], ms=5.5, mec="white", label="Simulated")
        ax[0].set(xlabel="Initial speed (m/s)", ylabel="Stopping distance (m)", title="Braking"); ax[0].legend()
        c = pd.DataFrame(d["convergence"])
        for (sc, arm), g in c.groupby(["scenario", "arm"]):
            g = g.sort_values("dt")
            ax[1].plot(1000 * g.dt, 100 * g.crashes / g.n, marker="o" if sc == "intersection" else "s", ms=5.5, mec="white",
                       color=ARM[arm], ls="-" if sc == "intersection" else ":")
        for sc, ls in (("Intersection", "-"), ("Braking", ":")):
            ax[1].plot([], [], color=MUTED, ls=ls, label=sc)
        ax[1].set(xlabel="Time step (ms)", ylabel="Runs with a crash (%)", title="Step size", ylim=(-3, 105), xticks=[25, 50, 100])
        ax[1].legend()
        w = pd.DataFrame(d["window"])
        for hit, colour, name in ((False, "#8c8c8c", "Passed"), (True, "#dc3c3d", "Crashed")):
            g = w[w.crashed == hit]
            ax[2].plot(g.offset, np.random.default_rng(0).uniform(-0.3, 0.3, len(g)) + hit, "o", ms=3.5, color=colour, alpha=0.7, mew=0)
        for e in (w.early.mean(), w.late.mean()):
            ax[2].axvline(e, color=MUTED, lw=1.5, ls=(0, (5, 3)))
        ax[2].set(xlabel="Arrival offset (s)", yticks=[0, 1], yticklabels=["Passed", "Crashed"], title="Crash window", ylim=(-0.6, 1.6))
        ax[2].grid(axis="y", visible=False)
        self.save(fig, "E0")
        self.note("e0-stop", 100 * max(abs(s.simulated / s.theory - 1)), "{:.1f}")
        self.note("e0-gap", d["interface_gap"], "{:.0e}" if d["interface_gap"] else "{:.0f}")
        q = d["detectors"]
        for k in ("runs", "ours", "sumo", "both"):
            self.note(f"e0-{k}", q[k])
        wrong = sum((w.crashed) != ((w.early < w.offset) & (w.offset < w.late)))
        self.note("e0-window-n", len(w)); self.note("e0-window-wrong", wrong)
        self.note("e0-same", 100 * c[c.dt == 0.05].same_outcome.min(), "{:.0f}")
        self.tables["E0-convergence"] = c

    # -- E1 -----------------------------------------------------------------------
    def e1(self):
        fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5), gridspec_kw={"wspace": 0.12, "width_ratios": [1, 1, 1]})
        order = ["none", "local", "cautious", "v2v", "oracle"]
        rows = []
        for a, block, title in zip(ax, ("intersection", "braking", "traffic"),
                                   ("Blind intersection", "Sudden braking", "Traffic grid")):
            df = self.data("E1", block)
            for y, arm in enumerate(order[::-1]):
                g = df[df.variant == arm]
                a.set_ylim(-0.6, 4.6)
                if g.empty:
                    a.text(0, y, " not run", va="center", color=MUTED, fontsize=8)
                    continue
                if block == "traffic":
                    p, lo, hi = ratio_bootstrap(g.crashes, g.vehicle_km / 100)
                    self.note(f"e1-traffic-{arm}", p, "{:.2f}"); self.note(f"e1-traffic-{arm}-ci", f"{lo:.2f} to {hi:.2f}")
                    self.note(f"e1-traffic-{arm}-k", int(g.crashes.sum())); self.note(f"e1-traffic-{arm}-km", g.vehicle_km.sum(), "{:.0f}")
                    self.note(f"e1-traffic-{arm}-enc", int(g.encounters.sum()))
                    self.note(f"e1-traffic-{arm}-perenc", 1000 * g.crashes.sum() / max(g.encounters.sum(), 1), "{:.2f}")
                else:
                    p, lo, hi = (100 * q for q in self.rate(f"e1-{block}-{arm}", int(g.crashed.sum()), len(g)))
                    r = self.real(g)
                    self.rate(f"e1-{block}-{arm}-real", int(r.crashed.sum()), len(r))
                a.barh(y, p, height=0.55, color=ARM[arm])
                a.plot([lo, hi], [y, y], color=INK, lw=1.2)
                a.text(hi, y, f"  {p:.1f}" if block != "traffic" else f"  {p:.2f}", va="center", fontsize=8.5)
                n = len(g)
                self.rate(f"e1-{block}-{arm}-stuck", int(g.timed_out.sum()), n)
                speed = g.lost_time.mean()
                rows.append({"scenario": block, "arm": ARM_NAME[arm], "runs": n, "crash": p, "lo": lo, "hi": hi,
                             "impact": g.impact_speed.mean(), "lead": g.lead_time.mean() if "lead_time" in g else math.nan,
                             "response": g.response_time.mean() if "response_time" in g else math.nan,
                             "distance": g[~g.crashed].min_distance.mean(), "lost": speed,
                             "false": 100 * g[g.safe == True].warned.mean() if "safe" in g and (g.safe == True).any() else math.nan,   # noqa: E712
                             "needless": 100 * g[g.safe == True].braked.mean() if "safe" in g and (g.safe == True).any() else math.nan})  # noqa: E712
            a.set_title(title); a.set_yticks(range(5)); a.set_yticklabels([ARM_NAME[k] for k in order[::-1]] if block == "intersection" else [])
            a.grid(axis="y", visible=False); a.set_xlim(0, None); a.margins(x=0.2)
            a.set_xlim(0, a.get_xlim()[1] * 1.15)
            a.set_xlabel("Runs with a crash (%)" if block != "traffic" else "Crashes per 100 vehicle-km")
        self.save(fig, "E1")
        self.tables["E1"] = t = pd.DataFrame(rows)
        for r in rows:
            arm = next(k for k, v in ARM_NAME.items() if v == r["arm"])
            for k in ("impact", "lead", "response", "distance", "lost", "false", "needless"):
                self.note(f"e1-{r['scenario']}-{arm}-{k}", r[k], "{:.1f}" if k not in ("lead", "response", "distance") else "{:.2f}")
        d = self.data("E1", "intersection")                 # who brakes needlessly, and who crashes
        for arm, g in d.groupby("variant"):
            for who, q in g[g.safe.astype(bool)].groupby(g.meta_violator.astype(bool)):
                self.rate(f"e1-needless-{arm}-{'inattentive' if who else 'yielding'}", int(q.braked.sum()), len(q))
            self.note(f"e1-new-{arm}", int((g.crashed & ~g.hazard.astype(bool)).sum()))
            for who, q in self.real(g).groupby(g.meta_violator.astype(bool)):
                self.rate(f"e1-crash-{arm}-{'inattentive' if who else 'yielding'}", int(q.crashed.sum()), len(q))
        tests = []
        for block in ("intersection", "braking"):
            p = self.data("E1", block).pivot(index="seed", columns="variant", values="crashed")
            for a, b in (("local", "v2v"), ("v2v", "oracle"), ("cautious", "v2v")):
                if a in p and b in p:
                    x, y, pv = mcnemar(p[a], p[b])
                    tests.append({"scenario": block, "first": a, "second": b, "only_first": x, "only_second": y, "p": pv})
        tr = self.data("E1", "traffic").pivot(index="seed", columns="variant", values="crashes")
        from scipy.stats import wilcoxon
        for a, b in (("local", "v2v"), ("v2v", "oracle"), ("cautious", "v2v")):
            d = tr[a] - tr[b]
            pv = float(wilcoxon(d, zero_method="zsplit").pvalue) if (d != 0).any() else 1.0
            tests.append({"scenario": "traffic", "first": a, "second": b, "only_first": int((d > 0).sum()), "only_second": int((d < 0).sum()), "p": pv})
            if (a, b) == ("local", "v2v"):
                m, lo, hi = bootstrap(d)
                self.note("e1-traffic-diff", f"{m:.2f} ({lo:.2f} to {hi:.2f})")
        tests = pd.DataFrame(tests)
        tests["p_holm"] = holm(tests.p)
        self.tables["E1-tests"] = tests
        for r in tests.itertuples():
            k = f"e1-test-{r.scenario}-{r.first}-{r.second}"
            self.note(k, "<0.001" if r.p_holm < 0.001 else f"{r.p_holm:.3f}")
            self.note(k + "-a", r.only_first); self.note(k + "-b", r.only_second)
        return t

    # -- E2 -----------------------------------------------------------------------
    def e2(self):
        df = self.real(self.data("E2", "visibility"))
        fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6), gridspec_kw={"wspace": 0.3})
        grids = {}
        for arm in ("local", "v2v"):
            grids[arm] = 100 * df[df.variant == arm].pivot_table(index="scenario.speed", columns="scenario.setback", values="crashed", aggfunc="mean")
        grids["prevented"] = grids["local"] - grids["v2v"]
        for a, (k, title) in zip(ax, (("local", "Local sensing only"), ("v2v", "V2V"), ("prevented", "Difference (points)"))):
            g = grids[k]
            a.imshow(g.values, origin="lower", cmap=CMAP, vmin=0, vmax=100, aspect="auto")
            for (i, j), v in np.ndenumerate(g.values):
                a.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8.5, color="white" if v > 45 else INK)
            a.set(xticks=range(g.shape[1]), xticklabels=[f"{c:g}" for c in g.columns], yticks=range(g.shape[0]),
                  yticklabels=[f"{c:g}" for c in g.index], xlabel="Building setback (m)", title=title)
            a.grid(False)
            self.tables[f"E2-{k}"] = g.reset_index()
        ax[0].set_ylabel("Speed (m/s)")
        for (i, sp) in enumerate(grids["local"].index):
            for sb in grids["local"].columns:
                for k in ("local", "v2v"):
                    self.note(f"e2-{k}-{sp:g}-{sb:g}", grids[k].loc[sp, sb], "{:.0f}")
        self.note("e2-visibility-n", df.groupby(["variant", "scenario.speed", "scenario.setback"]).size().min(), "{:.0f}")
        self.save(fig, "E2-visibility")

        h, d = self.data("E2", "headway"), self.data("E2", "density")
        fig, ax = plt.subplots(1, 4, figsize=(7.6, 2.4), gridspec_kw={"wspace": 0.35, "width_ratios": [1, 1, 1, 1.05]})
        for a, (sp, g) in zip(ax, h.groupby("scenario.speed")):
            for arm in ("local", "v2v"):
                self.curve(a, g[g.variant == arm], "scenario.headway", ARM[arm], ARM_NAME[arm], record=f"e2-headway-{arm}-{sp:g}")
            a.set(title=f"Platoon, {sp:g} m/s", xlabel="Headway (s)"); self.percent(a, "Runs with a crash (%)" if a is ax[0] else "")
        for arm in ("local", "v2v"):
            g = d[d.variant == arm]
            q = [(f, *ratio_bootstrap(k.crashes, k.vehicle_km / 100)) for f, k in (g.groupby("scenario.flow") if len(g) else ())]
            if q:
                x, p, lo, hi = map(np.array, zip(*q))
                ax[3].fill_between(x, lo, hi, color=ARM[arm], alpha=0.12, lw=0)
                ax[3].plot(x, p, "o-", color=ARM[arm], ms=5.5, mec="white")
                for f, m in zip(x, p):
                    self.note(f"e2-density-{arm}-{f:g}", m, "{:.2f}")
        ax[3].set(title="Traffic grid", xlabel="Flow (veh/h per road)", ylabel="Crashes per 100 veh-km"); ax[3].set_ylim(0, None)
       
        self.save(fig, "E2-headway-density")

    # -- E3 -----------------------------------------------------------------------
    def e3(self):
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.25})
        a, d = ax[0], self.real(self.data("E3", "intersection"))
        v = d[d.variant == "v2v"]
        comp = v["beacon.compensate_delay"].astype(bool)
        self.curve(a, v[comp], "radio.delay", ARM["v2v"], "V2V, delay compensated", record="e3-comp")
        self.curve(a, v[~comp], "radio.delay", "#0e3d7e", "V2V, not compensated", ls=":", marker="s", record="e3-raw")
        self.reference(a, d[d.variant == "local"], record="e3-local")
        a.set(xlabel="Packet delay (s)", title="Blind intersection"); self.percent(a)
        d = self.data("E3", "braking")
        self.curve(ax[1], d[d.variant == "v2v"], "radio.delay", ARM["v2v"], "V2V, delay compensated", record="e3-braking")
        self.reference(ax[1], d[d.variant == "local"], record="e3-braking-local")
        ax[1].set(xlabel="Packet delay (s)", title="Sudden braking"); self.percent(ax[1])
        self.save(fig, "E3")
        # Does V2V ever cause a crash that would not have happened anyway?
        d = self.data("E3", "intersection"); d = d[(d.variant == "v2v") & ~d.hazard.astype(bool)]
        for k, g in d.groupby(["beacon.compensate_delay", "radio.delay"]):
            self.note(f"e3-new-{'comp' if k[0] else 'raw'}-{k[1]}", 100 * g.crashed.mean(), "{:.1f}")

    # -- E4 -----------------------------------------------------------------------
    def e4(self):
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.25})
        d = self.real(self.data("E4", "intersection"))
        v = d[d.variant == "v2v"].assign(loss=lambda q: 100 * q["radio.loss"])
        for (b, g), colour, m in zip(v.groupby("radio.burst_length"), STEPS, "osD^"):
            name = "Independent losses" if b == 1 else f"Bursts of {b / 10:g} s on average"
            self.curve(ax[0], g, "loss", colour, name, marker=m, record=f"e4-b{b:g}")
        self.reference(ax[0], d[d.variant == "local"], record="e4-local")
        ax[0].set(xlabel="Average packet loss (%)", title="Blind intersection"); self.percent(ax[0])
        d = self.data("E4", "braking").assign(loss=lambda q: 100 * q["radio.loss"])
        self.curve(ax[1], d[d.variant == "v2v"], "loss", STEPS[0], "Independent losses", record="e4-braking")
        self.reference(ax[1], d[d.variant == "local"], record="e4-braking-local")
        ax[1].set(xlabel="Average packet loss (%)", title="Sudden braking"); self.percent(ax[1])
        self.save(fig, "E4")

    # -- E5 -----------------------------------------------------------------------
    def e5(self):
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.25})
        d = self.real(self.data("E5", "intersection")); v = d[d.variant == "v2v"]
        names = ["0.33", "0.5", "1", "2", "5", "10", "20", "ETSI"]
        pos = {k: i for i, k in enumerate(names)}
        for loss, colour, m, name in ((0.0, ARM["v2v"], "o", "No loss"), (0.7, "#0e3d7e", "s", "70% loss")):
            g = v[v["radio.loss"] == loss]
            self.curve(ax[0], g[g.rate != "ETSI"], "rate", colour, name, positions=pos, marker=m, record=f"e5-l{loss:g}")
            e = g[g.rate == "ETSI"]
            p, lo, hi = self.rate(f"e5-l{loss:g}-ETSI", int(e.crashed.sum()), len(e))
            off = -0.12 if loss == 0 else 0.12
            ax[0].plot([7 + off] * 2, [100 * lo, 100 * hi], color=colour, lw=1.5)
            ax[0].plot(7 + off, 100 * p, m, color=colour, ms=6.5, mec="white", clip_on=False)
        for scene in ("intersection", "braking"):                  # what each policy costs in packets per car
            q = self.data("E5", scene); q = q[q.variant == "v2v"]
            for k, g in q.groupby("rate"):
                self.note(f"e5-sent-{scene}-{k.replace(' + ', '-')}", g.packets.sum() / g.vehicle_s.sum(), "{:.1f}")
        self.reference(ax[0], d[d.variant == "local"], record="e5-local")
        ax[0].set(xticks=range(8), xticklabels=names, xlabel="Broadcast rate (Hz), and ETSI adaptive rule", title="Blind intersection")
        self.percent(ax[0])
        d = self.data("E5", "braking"); names = ["1", "2", "5", "10", "ETSI", "1 + alert"]
        for i, k in enumerate(names):
            g = d[(d.variant == "v2v") & (d.rate == k)]
            p, lo, hi = self.rate(f"e5-braking-{k.replace(' + ', '-')}", int(g.crashed.sum()), len(g))
            ax[1].plot([i, i], [100 * lo, 100 * hi], color=ARM["v2v"], lw=1.5)
            ax[1].plot(i, 100 * p, "o", color=ARM["v2v"], ms=6.5, mec="white", clip_on=False)
        self.reference(ax[1], d[d.variant == "local"], record="e5-braking-local")
        ax[1].set(xticks=range(6), xticklabels=names, xlabel="Broadcast rate (Hz) or policy", title="Sudden braking"); self.percent(ax[1])
        self.save(fig, "E5")

    # -- E6 -----------------------------------------------------------------------
    def e6(self):
        d = self.real(self.data("E6")); v = d[d.variant == "v2v"].copy()
        v["mean_age"] = v.mean_age.fillna(3.0)
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"wspace": 0.25})
        edges = np.quantile(v.mean_age, np.linspace(0, 1, 11))
        v["bin"] = np.clip(np.digitize(v.mean_age, edges[1:-1]), 0, 9)
        x = v.groupby("bin").mean_age.mean().to_dict()
        c = self.curve(ax[0], v, "bin", ARM["v2v"], "V2V (tenths of runs)", positions=x)
        loc = self.reference(ax[0], d[d.variant == "local"], record="e6-local")
        ax[0].set(xlabel="Mean age of information (s)", title="Risk against information age"); self.percent(ax[0])
        xs, ps = np.array(sorted(c)), np.array([c[k] for k in sorted(c)])
        cross = next((xs[i - 1] + (loc - ps[i - 1]) / (ps[i] - ps[i - 1]) * (xs[i] - xs[i - 1]) for i in range(1, len(xs)) if ps[i] >= loc > ps[i - 1]), math.nan)
        self.note("e6-breakeven", cross, "{:.1f}")
        half = next((xs[i - 1] + (loc / 2 - ps[i - 1]) / (ps[i] - ps[i - 1]) * (xs[i] - xs[i - 1]) for i in range(1, len(xs)) if ps[i] >= loc / 2 > ps[i - 1]), math.nan)
        self.note("e6-half", half, "{:.1f}")
        # Main source of age: whichever impairment contributes most to the expected age.
        gap = 1 / (v["beacon.rate_hz"] * (1 - v["radio.loss"]))
        rate_part = 1 / (2 * v["beacon.rate_hz"])
        parts = pd.DataFrame({"Delay": v["radio.delay"], "Loss": gap - 1 / v["beacon.rate_hz"], "Low rate": rate_part})
        v["cause"] = parts.idxmax(axis=1)
        for cause, colour, m in (("Delay", "#6a4ce2", "o"), ("Loss", "#ee7fac", "s"), ("Low rate", "#008a17", "D")):
            g = v[v.cause == cause].copy()
            if len(g) < 40:
                continue
            q = np.quantile(g.mean_age, np.linspace(0, 1, 6))
            g["b"] = np.clip(np.digitize(g.mean_age, q[1:-1]), 0, 4)
            self.curve(ax[1], g, "b", colour, f"{cause} dominates", positions=g.groupby("b").mean_age.mean().to_dict(), marker=m)
            self.note(f"e6-n-{cause.split()[0].lower()}", len(g))
        ax[1].set(xlabel="Mean age of information (s)", title="By main cause of the age"); self.percent(ax[1], "")
        self.save(fig, "E6")
        self.note("e6-n", len(v))
        import statsmodels.api as sm
        z = lambda s: (s - s.mean()) / s.std()
        y = v.crashed.astype(float)
        base = sm.add_constant(pd.DataFrame({"age": z(v.mean_age), "age2": z(v.mean_age) ** 2}))
        full = base.assign(delay=z(v["radio.delay"]), loss=z(v["radio.loss"]), rate=z(np.log(v["beacon.rate_hz"])))
        try:
            m0, m1 = sm.Logit(y, base).fit(disp=0), sm.Logit(y, full).fit(disp=0)
            from scipy.stats import chi2
            self.note("e6-r2-age", m0.prsquared, "{:.2f}"); self.note("e6-r2-all", m1.prsquared, "{:.2f}")
            p = chi2.sf(2 * (m1.llf - m0.llf), 3)
            self.note("e6-extra-p", "<0.001" if p < 0.001 else f"{p:.3f}")
            self.tables["E6-logit"] = pd.DataFrame({"coef": m1.params, "se": m1.bse, "p": m1.pvalues}).reset_index(names="term")
        except Exception as e:                       # separation in tiny samples
            self.note("e6-r2-age", "n/a"); self.note("e6-r2-all", "n/a"); self.note("e6-extra-p", "n/a")

    # -- E7 -----------------------------------------------------------------------
    def e7(self):
        d = self.data("E7")
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"wspace": 0.28})
        for arm in ("local", "v2v", "oracle"):
            g = d[d.variant == arm]
            crash, need, false = [], [], []
            for th, q in g.groupby("threshold"):
                s, r = q[q.safe.astype(bool)], self.real(q)
                crash.append(100 * r.crashed.mean()); need.append(100 * s.braked.mean())
                false.append(100 * q.false_warnings.sum() / max(q.warnings.sum(), 1))
                self.note(f"e7-{arm}-crash-{th}", crash[-1], "{:.1f}"); self.note(f"e7-{arm}-needless-{th}", need[-1], "{:.1f}")
                self.note(f"e7-{arm}-false-{th}", false[-1], "{:.1f}")
            ths = sorted(g.threshold.unique(), key=float)
            ax[0].plot(need, crash, "o-", color=ARM[arm], ms=5.5, mec="white", label=ARM_NAME[arm], clip_on=False, zorder=3)
            ax[1].plot([float(t) for t in ths], false, "o-", color=ARM[arm], ms=5.5, mec="white", label=ARM_NAME[arm], clip_on=False)
        ax[0].set(xlabel="Safe passes with unnecessary braking (%)", title="Safety against comfort"); self.percent(ax[0]); ax[0].set_xlim(-1, None)
       
        ax[1].set(xlabel="Braking threshold (m/s²)", ylabel="Warnings that were false (%)", title="False warnings"); ax[1].set_ylim(0, None)
        self.note("e7-safe-n", d[d.safe.astype(bool)].groupby(["variant", "threshold"]).size().min(), "{:.0f}")
        self.save(fig, "E7")

    # -- E8 -----------------------------------------------------------------------
    def e8(self):
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.28})
        d = self.real(self.data("E8", "intersection")).assign(share=lambda q: 100 * q.adoption)
        c = self.curve(ax[0], d, "share", ARM["v2v"], "Measured", record="e8")
        x = np.linspace(0, 100, 50)
        top, bottom = c[0.0], c[100.0]
        ax[0].plot(x, top - (top - bottom) * (x / 100) ** 2, color=MUTED, lw=1.5, ls=(0, (5, 3)), label="If both cars must have V2V")
        ax[0].set(xlabel="Cars with V2V (%)", title="Blind intersection"); self.percent(ax[0])
        t = self.data("E8", "traffic")
        q = [(100 * a, *ratio_bootstrap(g.crashes, g.vehicle_km / 100)) for a, g in (t.groupby("adoption") if len(t) else ())]
        if q:
            x, p, lo, hi = map(np.array, zip(*q))
            ax[1].fill_between(x, lo, hi, color=ARM["v2v"], alpha=0.12, lw=0); ax[1].plot(x, p, "o-", color=ARM["v2v"], ms=5.5, mec="white")
            for a, m, l, h in zip(x, p, lo, hi):
                self.note(f"e8-traffic-{a:g}", m, "{:.2f}"); self.note(f"e8-traffic-{a:g}-ci", f"{l:.2f} to {h:.2f}")
        ax[1].set(xlabel="Cars with V2V (%)", ylabel="Crashes per 100 vehicle-km", title="Traffic grid"); ax[1].set_ylim(0, None)
        self.save(fig, "E8")

    # -- E9 -----------------------------------------------------------------------
    def e9(self):
        d = self.data("E9", "intersection")
        fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.6), gridspec_kw={"wspace": 0.35})
        for a, sub, metric, label, title in ((ax[0], self.real(d), "crashed", "Crashes that still happen (%)", "Safety"),
                                             (ax[1], d[d.safe.astype(bool)], "braked", "Safe passes with braking (%)", "Unnecessary braking")):
            key = "crash" if a is ax[0] else "needless"
            v = sub[sub.variant == "v2v"]
            self.curve(a, v[v.claim == "honest"], "gnss.bias_std", ARM["v2v"], "V2V, honest accuracy", metric, record=f"e9-{key}-honest")
            self.curve(a, v[v.claim == "overconfident"], "gnss.bias_std", "#0e3d7e", "V2V, claims 0.5 m", metric, ls=":", marker="s", record=f"e9-{key}-over")
            self.curve(a, sub[sub.variant == "local"], "gnss.bias_std", ARM["local"], "Local sensing only", metric, marker="D", record=f"e9-{key}-local")
            a.set(xlabel="Position error (m, 1σ per axis)", title=title); self.percent(a, label)
       
        b = self.data("E9", "braking")
        for arm in ("local", "v2v"):
            self.curve(ax[2], b[b.variant == arm], "gnss.bias_std", ARM[arm], "V2V, honest accuracy" if arm == "v2v" else ARM_NAME[arm],
                       marker="o" if arm == "v2v" else "D", record=f"e9-braking-{arm}")
        ax[2].set(xlabel="Position error (m, 1σ per axis)", title="Sudden braking"); self.percent(ax[2], "Runs with a crash (%)")
        self.save(fig, "E9")

    # -- E10 ----------------------------------------------------------------------
    def e10(self):
        fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw={"wspace": 0.25})
        d = self.real(self.data("E10", "corner"))
        sets = sorted(d["scenario.setback"].unique()); w = 0.19
        for k, (name, colour, sub) in enumerate((
                ("Local sensing only", ARM["local"], d[d.variant == "local"]),
                ("V2V, simple channel", "#84b9f3", d[(d.variant == "v2v") & (d.channel == "simple")]),
                ("V2V, realistic, 20 dBm", ARM["v2v"], d[(d.variant == "v2v") & (d.channel == "physical")]),
                ("V2V, realistic, 0 dBm", "#0e3d7e", d[(d.variant == "v2v") & (d.channel == "physical, 0 dBm")]))):
            for i, s in enumerate(sets):
                g = sub[sub["scenario.setback"] == s]
                key = ("local", "simple", "physical", "weak")[k]
                p, lo, hi = (100 * q for q in self.rate(f"e10-{key}-{s:g}", int(g.crashed.sum()), len(g)))
                self.note(f"e10-{key}-{s:g}-pdr", 100 * g.delivery.mean(), "{:.0f}")
                x = i + (k - 1.5) * (w + 0.02)
                ax[0].bar(x, p, w, color=colour, label=name if i == 0 else None); ax[0].plot([x, x], [lo, hi], color=INK, lw=1)
        ax[0].set(xticks=range(len(sets)), xticklabels=[f"{s:g}" for s in sets], xlabel="Building setback (m)", title="Radio around the corner")
        ax[0].grid(axis="x", visible=False); self.percent(ax[0])
        c = self.real(self.data("E10", "congestion"))
        for (r, g), colour, m in zip(c.groupby("beacon.rate_hz"), STEPS, "osD"):
            self.curve(ax[1], g, "radio.background_vehicles", colour, f"{r:g} Hz", marker=m, record=f"e10-load-{r:g}")
            for n, q in g.groupby("radio.background_vehicles"):
                self.note(f"e10-load-{r:g}-{n}-pdr", 100 * q.delivery.mean(), "{:.0f}")
        self.reference(ax[1], d[(d.variant == "local") & (d["scenario.setback"] == 1)])
        ax[1].set(xlabel="Other transmitters sharing the channel", title="Channel congestion"); self.percent(ax[1], "")
        t = self.data("E10", "traffic")
        if len(t):
            p, lo, hi = ratio_bootstrap(t.crashes, t.vehicle_km / 100)
            self.note("e10-traffic", p, "{:.2f}"); self.note("e10-traffic-ci", f"{lo:.2f} to {hi:.2f}"); self.note("e10-traffic-pdr", 100 * t.delivery.mean(), "{:.0f}")
        self.save(fig, "E10")

    # -- E11 ----------------------------------------------------------------------
    def e11(self):
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.25})
        for a, block, x, xl, title in ((ax[0], "intersection", "scenario.speed", "Speed (m/s)", "Blind intersection"),
                                       (ax[1], "braking", "scenario.headway", "Headway (s)", "Sudden braking")):
            d = self.real(self.data("E11", block))
            for arm in ("local", "v2v"):
                for mode, ls, m in (("auto", "-", "o"), ("warn", ":", "s")):
                    g = d[(d.variant == arm) & (d["policy.response"] == mode)]
                    self.curve(a, g, x, ARM[arm], f"{ARM_NAME[arm]}, {'car brakes' if mode == 'auto' else 'driver warned'}", ls=ls, marker=m,
                               record=f"e11-{block}-{arm}-{mode}")
            a.set(xlabel=xl, title=title); self.percent(a)
       
        self.save(fig, "E11")

    # -- output --------------------------------------------------------------------
    def run(self) -> None:
        for e in ["E0"] + available():
            f = self.dir / (f"{e}.json" if e == "E0" else f"{e}.parquet")
            if f.exists():
                getattr(self, e.lower())()
                print(f"  {e} analysed")
            else:
                print(f"  {e}: no data, skipped")
        runs = sum(len(pd.read_parquet(p, columns=["seed"])) for p in self.dir.glob("E*.parquet"))
        self.note("runs-total", f"{runs:,}")
        stuck = sum(int(pd.read_parquet(p, columns=["timed_out"]).timed_out.sum()) for p in self.dir.glob("E*.parquet"))
        self.note("stuck-total", stuck); self.note("stuck-pct", 100 * stuck / max(runs, 1), "{:.1f}")
        lines = [rf"\expandafter\def\csname v@{k}\endcsname{{{v}}}" for k, v in sorted(self.numbers.items())]
        (self.dir / "numbers.tex").write_text("% Generated by scripts/analyse.py; do not edit\n" + "\n".join(lines) + "\n")
        (self.dir / "numbers.json").write_text(json.dumps(self.numbers, indent=1, sort_keys=True))
        for k, t in self.tables.items():
            t.to_csv(self.dir / f"table-{k}.csv", index=False, float_format="%.4g")


def analyse(tier: str) -> Analysis:
    a = Analysis(tier)
    a.run()
    return a
