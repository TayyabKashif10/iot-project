"""Runs the experiments defined in ``experiments/*.yaml``: parallel, cached, resumable."""

from __future__ import annotations

import hashlib
import itertools
import json
import math

import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import psutil
import yaml

from v2v import rng
from v2v.config import Config
from v2v.worker import run_chunk

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
CALIBRATED = ROOT / "configs" / "calibrated.yaml"
# Calibration uses seeds below 5000. Only the full tier ever sees the evaluation seeds.
SEED0 = {"smoke": 5_000, "quick": 5_000, "full": 10_000}
TIERS = ("smoke", "quick", "full")
_BEHAVIOUR = ("agent", "env", "sim", "scenarios")       # code that can change a simulation


def code_hash() -> str:
    """Hash of everything that can change a simulation result."""
    h = hashlib.sha256()
    src = ROOT / "src" / "v2v"
    files = [src / f for f in ("config.py", "geometry.py", "rng.py", "roadmap.py", "metrics/summary.py")]
    for d in _BEHAVIOUR:
        files += sorted((src / d).glob("*.py"))
    for f in files:
        h.update(f.name.encode() + f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def git_commit() -> str:
    try:
        run = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = run("status", "--porcelain", "--", "src", "experiments", "configs")
        return run("rev-parse", "--short=10", "HEAD") + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def calibrated(arm: str) -> dict:
    if not CALIBRATED.exists() or arm == "none":
        return {}
    data = yaml.safe_load(CALIBRATED.read_text(encoding="utf-8"))
    return data.get("local" if arm == "local" else "v2v", {})


def load(exp: str) -> dict:
    return yaml.safe_load((ROOT / "experiments" / f"{exp}.yaml").read_text(encoding="utf-8"))


def available() -> list[str]:
    return sorted((p.stem for p in (ROOT / "experiments").glob("E*.yaml")), key=lambda s: int(s[1:]))


def _sampled(spec: dict, seed: int) -> dict:
    out = {}
    for key, (kind, lo, hi) in spec.items():
        u = rng.uniform(seed, f"design:{key}")
        out[key] = lo + u * (hi - lo) if kind == "linear" else math.exp(math.log(lo) + u * math.log(hi / lo))
    return out


def jobs(spec: dict, tier: str) -> list[tuple[dict, Config]]:
    """Expand blocks x factor grid x variants x seeds into (labels, config) pairs."""
    out = []
    tuned = {arm: calibrated(arm) for arm in ("none", "local", "v2v", "oracle")}
    for block in spec["blocks"]:
        n = block["seeds"][tier]
        factors = block.get("factors", {})
        for variant in block["variants"]:
            names = [f for f in factors if f not in variant.get("ignores", [])]
            for values in itertools.product(*(factors[f] for f in names)):
                labels, over = {}, dict(block.get("base", {})) | variant.get("set", {})
                for f, v in zip(names, values):
                    if isinstance(v, dict):                          # several settings moved together
                        labels[f] = v["label"]
                        over |= v["set"]
                    else:
                        labels[f] = v
                        over[f] = v
                burst, loss = over.get("radio.burst_length", 1), over.get("radio.loss", 0)
                if burst > 1 and (loss >= 1 or burst < 1 / (1 - loss) - 1e-9):
                    continue                                         # no such bursty process exists
                arm = variant["arm"]
                cell = Config(arm=arm).with_(tuned[arm] | over)              # validated once per cell
                for k in range(n):
                    seed = SEED0[tier] + k
                    extra = _sampled(block["sample"], seed) if "sample" in block and variant.get("sampled", True) else {}
                    cfg = cell.model_copy(update={"seed": seed})
                    if extra:
                        cfg = cfg.with_(extra)
                    out.append(({"block": block["name"], "variant": variant["label"], **labels, **extra}, cfg))
    return out


def _cost(cfg: Config) -> float:
    s = cfg.scenario
    return {"intersection": 1.0, "braking": 1.0 * s.platoon}.get(s.name, 0.35 * s.duration * (s.flow / 300) ** 1.5)


def workers() -> int:
    """Physical cores, unless memory is short: about 90 MB per worker (measured), leaving 250 MB free."""
    free = (psutil.virtual_memory().available - 2.5e8) / 9e7
    return int(max(1, min((psutil.cpu_count(logical=False) or 4) - 1, free)))


def execute(configs: list[Config], n_workers: int | None = None, quiet: bool = False) -> dict[str, dict]:
    """Rows by config digest. Finished runs are cached on disk, so interrupted batches resume."""
    cache = RESULTS / "cache" / f"{code_hash()}.jsonl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    done: dict[str, dict] = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                done[r["config"]] = r
            except json.JSONDecodeError:
                pass                                                 # a line cut short by an interruption
    todo = {c.digest(): c for c in configs}
    todo = [c for k, c in todo.items() if k not in done]
    if todo:
        # Group by seed and scenario so workers reuse counterfactual runs and road maps.
        todo.sort(key=lambda c: (c.scenario.model_dump_json(), c.seed))
        chunks, cur, cost = [], [], 0.0
        for c in todo:
            cur.append(c.model_dump()); cost += _cost(c)
            if cost >= 30:
                chunks.append(cur); cur, cost = [], 0.0
        if cur:
            chunks.append(cur)
        n = n_workers or workers()
        t0, finished = time.time(), 0
        with ProcessPoolExecutor(min(n, len(chunks))) as pool, cache.open("a", encoding="utf-8") as f:
            step = max(1, len(chunks) // 10)
            for i, fut in enumerate(as_completed([pool.submit(run_chunk, c) for c in chunks]), 1):
                for r in fut.result():
                    done[r["config"]] = r
                    f.write(json.dumps(r) + "\n")
                    finished += 1
                f.flush()
                if not quiet and (i % step == 0 or i == len(chunks)):
                    print(f"  {finished}/{len(todo)} runs, {time.time() - t0:.0f} s", flush=True)
    return done


def run_experiment(exp: str, tier: str = "smoke", n_workers: int | None = None):
    import pandas as pd                      # not at module level: workers must stay small
    spec = load(exp)
    work = jobs(spec, tier)
    print(f"{exp}: {spec['question']}\n  {len(work)} runs ({tier})", flush=True)
    rows = execute([c for _, c in work], n_workers)
    df = pd.DataFrame([labels | rows[c.digest()] for labels, c in work])
    df["code"], df["commit"], df["tier"] = code_hash(), git_commit(), tier
    out = RESULTS / tier / f"{exp}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df
