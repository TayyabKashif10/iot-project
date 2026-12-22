"""E0: is the simulator trustworthy? Writes results/<tier>/E0.json.

a) stopping distance against theory  b) time-step convergence  c) the two SUMO interfaces agree
d) our collision detector agrees with SUMO's  e) crash window agrees with constant-speed geometry
"""

import argparse
import json

import numpy as np

from v2v.config import Config
from v2v.experiments import RESULTS, calibrated, execute
from v2v.sim.actuator import Actuator
from v2v.sim.runner import simulate


def stopping():
    out = []
    for v0 in (8.0, 14.0, 20.0, 27.0, 33.0):
        act, v, d, dt = Actuator(0.05, 2, 8, 0.1, 0.15), v0, 0.0, 0.05
        while v > 0:
            w = act.step(v, -8)
            d += (v + w) / 2 * dt
            v = w
        out.append({"speed": v0, "simulated": d, "theory": v0 * 0.25 + v0 ** 2 / 16})
    return out


def convergence(n):
    """Same seeds, finer and finer steps."""
    out = []
    for name, over, steps in (("intersection", {"scenario.speed": 17.0, "scenario.setback": 1.0}, (0.1, 0.05, 0.025)),
                              ("braking", {"scenario.speed": 25.0, "scenario.headway": 0.4}, (0.1, 0.05, 0.025))):
        for arm in ("local", "v2v"):
            for dt in steps:
                k = n if name == "intersection" else n // 3
                cs = [Config(seed=6000 + s, arm=arm).with_(calibrated(arm) | over | {"scenario.name": name, "dt": dt})
                      for s in range(k)]
                rows = execute(cs, quiet=True)
                hit = np.array([rows[c.digest()]["crashed"] for c in cs])
                out.append({"scenario": name, "arm": arm, "dt": dt, "n": k, "crashes": int(hit.sum()), "outcomes": hit.tolist()})
    for r in out:
        ref = next(q for q in out if (q["scenario"], q["arm"], q["dt"]) == (r["scenario"], r["arm"], 0.025))
        r["same_outcome"] = float(np.mean(np.array(r["outcomes"]) == np.array(ref["outcomes"])))
    for r in out:
        del r["outcomes"]
    return out


def interfaces(n):
    worst = 0.0
    for s in range(n):
        a, b = (simulate(Config(seed=6000 + s), trace=True, use_traci=t).trace for t in (False, True))
        worst = max([worst] + [abs(p["x"] - q["x"]) + abs(p["y"] - q["y"]) for (_, f), (_, g) in zip(a, b) for p, q in zip(f, g)])
    return worst


def detectors(n):
    ours = sumo = both = 0
    for s in range(n):
        r = simulate(Config(seed=6000 + s, arm="none"))
        a, b = bool(r.truth.collisions), bool(r.sumo_pairs)
        ours, sumo, both = ours + a, sumo + b, both + (a and b)
    return {"runs": n, "ours": ours, "sumo": sumo, "both": both}


def window(n):
    """Crashes against the arrival offset, for straight crossings at constant speed."""
    out = []
    for s in range(n):
        r = simulate(Config(seed=6000 + s, arm="none").with_({"scenario.maneuvers": "straight"}))
        va, vb = r.meta["va"], r.meta["vb"]
        out.append({"offset": r.meta["offset"], "crashed": bool(r.truth.collisions),
                    "early": -5.7 / vb - 0.9 / va, "late": 5.7 / va + 0.9 / vb})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="smoke", choices=("smoke", "quick", "full"))
    tier = ap.parse_args().tier
    k = {"smoke": 1, "quick": 4, "full": 12}[tier]
    res = {"stopping": stopping(), "convergence": convergence(15 * k), "interface_gap": interfaces(2 * k),
           "detectors": detectors(25 * k), "window": window(25 * k)}
    out = RESULTS / tier / "E0.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    worst = max(abs(r["simulated"] / r["theory"] - 1) for r in res["stopping"])
    wrong = sum(w["crashed"] != (w["early"] < w["offset"] < w["late"]) for w in res["window"])
    print(f"E0: stopping distance within {100 * worst:.1f}% of theory; interfaces differ by {res['interface_gap']:.1e} m; "
          f"detectors {res['detectors']}; {wrong} of {len(res['window'])} crash-window predictions wrong")
    for r in res["convergence"]:
        print("   ", r)
