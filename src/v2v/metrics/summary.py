"""One simulation -> one flat row of metrics."""

from __future__ import annotations

import math
from functools import lru_cache

from v2v.config import Config
from v2v.sim.runner import Result, simulate

SAFE_PASS = 3.0          # m; without avoidance the cars pass at least this far apart
HORIZON = 6.0            # s; a crossing hazard "begins" this long before impact


@lru_cache(maxsize=20_000)
def _counterfactual(scenario_json: str, vehicle_json: str, seed: int, dt: float):
    import json
    cfg = Config.model_validate({"seed": seed, "dt": dt, "arm": "none", "scenario": json.loads(scenario_json),
                                 "vehicle": json.loads(vehicle_json)})
    r = simulate(cfg)
    first = r.truth.collisions[0].t if r.truth.collisions else math.nan
    return first, min(r.truth.min_distance.values(), default=math.nan)


def counterfactual(cfg: Config) -> tuple[float, float]:
    """(impact time or nan, closest approach) had nobody reacted, same seed."""
    return _counterfactual(cfg.scenario.model_dump_json(), cfg.vehicle.model_dump_json(), cfg.seed, cfg.dt)


def summarise(cfg: Config, r: Result) -> dict:
    name, hits = cfg.scenario.name, r.truth.collisions
    # With a scripted hazard, only reactions after it begins are reactions to it.
    start = r.hazard_t if r.hazard_t is not None else -math.inf
    warn = min((w.t for w in r.warnings if w.t >= start), default=math.nan)
    brake = min((t for t, _ in r.brakes if t >= start), default=math.nan)
    first = min((w for w in r.warnings if w.t >= start), key=lambda w: w.t, default=None)
    row = {
        "seed": cfg.seed, "arm": cfg.arm, "scenario": name, "crashed": bool(hits), "crashes": len(hits),
        "crash_t": hits[0].t if hits else math.nan,
        "impact_speed": max((c.impact_speed for c in hits), default=math.nan),
        "min_distance": min(r.truth.min_distance.values(), default=math.nan),
        "warned": first is not None, "warn_t": warn, "braked": not math.isnan(brake), "brake_t": brake,
        "warnings": len(r.warnings), "false_warnings": sum(w.false for w in r.warnings),
        "warn_source": first.source if first else "", "warn_age": first.age if first else math.nan,
        "warn_ttc": sum(min(w.ttc, 99) for w in r.warnings) / len(r.warnings) if r.warnings else math.nan,
        "mean_age": sum(r.ages) / len(r.ages) if r.ages else math.nan,
        "delivery": r.delivery_ratio, "packets": r.packets_sent, "vehicle_s": 3600 * r.vehicle_hours, "lost_time": r.lost_time, "vehicle_km": r.vehicle_km,
        "encounters": r.encounters, "duration": r.duration, "timed_out": r.timed_out,
        "sumo_agrees": {(f"v{c.a}", f"v{c.b}") for c in hits} <= {tuple(sorted(p)) for p in r.sumo_pairs},
    }
    if name != "traffic":
        impact, closest = counterfactual(cfg)
        hazard = r.hazard_t if r.hazard_t is not None else impact - HORIZON
        real = not math.isnan(impact) and not r.meta.get("mild", False)
        row |= {"cf_impact_t": impact, "cf_distance": closest, "hazard": real,
                "safe": bool(r.meta.get("mild", math.isnan(impact) and closest > SAFE_PASS)),
                "lead_time": impact - warn if real else math.nan,
                "response_time": brake - hazard if real else math.nan}
    row |= {f"meta_{k}": v for k, v in r.meta.items()}
    return row
