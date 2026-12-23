"""Everything from scratch: data -> figures -> videos -> report -> slides.

--tier smoke   checks the whole chain in a few minutes (numbers meaningless)
--tier quick   rough answers from pilot seeds
--tier full    the reported results; interrupted runs resume where they stopped
"""

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

from v2v.experiments import RESULTS, ROOT, available, run_experiment


def step(name, *cmd, cwd=ROOT):
    print(f"\n== {name}", flush=True)
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True)


def latex(folder: str, tier: str):
    if not shutil.which("pdflatex"):
        print(f"   pdflatex not found: skipping {folder}")
        return
    d = ROOT / folder
    (d / "tier.tex").write_text(f"\\newcommand{{\\results}}{{../results/{tier}}}\n")
    job = "main" if tier == "full" else f"main-{tier}"           # never overwrite the real documents with test numbers
    for _ in range(3):
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"-jobname={job}", "main.tex"], cwd=d, capture_output=True,
                           text=True, errors="replace")
        if r.returncode:
            sys.exit(f"{folder} failed to compile:\n" + r.stdout[-2500:])
    print(f"   wrote {folder}/{job}.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", default="smoke", choices=("smoke", "quick", "full"))
    ap.add_argument("--workers", type=int)
    ap.add_argument("--recalibrate", action="store_true", help="also redo the threshold calibration")
    ap.add_argument("--skip-videos", action="store_true")
    a = ap.parse_args()
    t0, py = time.time(), sys.executable
    step("SUMO self-check", py, "scripts/check_sumo.py")
    if a.recalibrate:
        step("Calibration", py, "scripts/calibrate.py")
    step("E0 validation", py, "scripts/validate.py", "--tier", a.tier)
    for e in available():
        print()
        run_experiment(e, a.tier, a.workers)
    step("Analysis", py, "scripts/analyse.py", "--tier", a.tier)
    if not a.skip_videos:
        for s in ("intersection", "braking", "traffic"):
            step(f"Video: {s}", py, "-m", "v2v.cli", "compare", s)
    print("\n== Documents")
    latex("report", a.tier)
    latex("slides", a.tier)
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Data, tables and figures: {RESULTS / a.tier}")


if __name__ == "__main__":
    main()
