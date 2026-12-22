"""Choose braking thresholds for each arm by the same procedure, on seeds never used for evaluation.

Score = crash rate on real hazards + 0.1 x unnecessary-braking rate on safe passes: a crash is
worth ten needless brake applications. Settings within 0.01 of the best score are treated as tied, and
the tied setting closest to the design values (3.0 and 4.5 m/s^2) wins, not one at the edge of the grid.
"""

import argparse
import itertools

import pandas as pd
import yaml

from v2v.config import Config
from v2v.experiments import CALIBRATED, execute


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=200)
    n = ap.parse_args().seeds
    work, report, chosen = [], [], {}
    grid = [(b, p) for b, p in itertools.product((2.0, 2.5, 3.0, 3.5, 4.0, 5.0), (3.0, 3.5, 4.0, 4.5, 5.0, 6.0)) if p >= b]
    for arm, (b, p) in itertools.product(("local", "v2v"), grid):
        over = {"policy.brake_decel": b, "policy.priority_brake_decel": p, "policy.warn_decel": max(1.5, b - 1.0)}
        for s in range(n):
            speed = (11.0, 14.0, 17.0)[s % 3]
            work.append((arm, b, p, Config(seed=s, arm=arm).with_(over | {"scenario.speed": speed})))
    rows = execute([w[3] for w in work])
    df = pd.DataFrame([{"arm": a, "brake": b, "priority": p} | rows[c.digest()] for a, b, p, c in work])
    for (arm, b, p), g in df.groupby(["arm", "brake", "priority"]):
        crash, needless = g[g.hazard].crashed.mean(), g[g.safe].braked.mean()
        report.append((arm, b, p, crash, needless, crash + 0.1 * needless))
    rep = pd.DataFrame(report, columns=["arm", "brake", "priority", "crash", "needless", "score"])
    for arm, g in rep.groupby("arm"):
        g = g.assign(distance=(g.brake - 3.0).abs() + (g.priority - 4.5).abs()).sort_values(["score", "distance"])
        tied = g[g.score <= g.score.min() + 0.01]
        w = tied.sort_values("distance").iloc[0]
        print(f"\n{arm}: {len(tied)} of {len(g)} settings tied; chose {w.brake}/{w.priority}\n{g.head(5).to_string(index=False)}")
        chosen[arm] = {"policy.brake_decel": float(w.brake), "policy.priority_brake_decel": float(w.priority),
                       "policy.warn_decel": max(1.5, float(w.brake) - 1.0)}
    rep.to_csv(CALIBRATED.with_suffix(".csv"), index=False, float_format="%.4f")
    CALIBRATED.write_text(f"# Written by scripts/calibrate.py ({n} seeds per setting)\n" + yaml.safe_dump(chosen))


if __name__ == "__main__":
    main()
