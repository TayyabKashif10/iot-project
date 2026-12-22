"""Milestone gates: does the system behave as physics and geometry say it must?"""

import pytest

from v2v.config import Config
from v2v.geometry import sat_gap
from v2v.metrics.summary import summarise
from v2v.sim.runner import simulate

pytestmark = pytest.mark.slow
SEEDS = range(60)


def run(arm, seed, **over):
    c = Config(seed=seed, arm=arm).with_({k.replace("__", "."): v for k, v in over.items()})
    return summarise(c, simulate(c))


def test_unprotected_cars_crash_exactly_when_their_arrivals_overlap():
    """Straight crossing at constant speed: the overlap window follows from lengths and speeds alone."""
    for s in SEEDS:
        r = run("none", s, scenario__maneuvers="straight")
        va, vb, off = r["meta_va"], r["meta_vb"], r["meta_offset"]
        # B enters A's lane when its front reaches the lane edge of A's body and leaves with its tail.
        L, W = 4.8, 1.8
        early = -(L + W / 2) / vb - W / 2 / va - 0.02
        late = (L + W / 2) / va + W / 2 / vb + 0.02
        near = min(abs(off - early), abs(off - late)) < 0.12
        assert near or r["crashed"] == (early < off < late), (s, off, early, late)


def test_perfect_information_prevents_every_crash():
    for s in SEEDS:
        assert not run("oracle", s)["crashed"], s


def test_perfect_information_prevents_platoon_crashes():
    for s in range(6):
        assert not run("oracle", s, scenario__name="braking", scenario__headway=1.0)["crashed"], s


def _sight_limited(speed, setback):
    """Can A still stop once B becomes visible, both arriving together at the same speed?

    Line of sight just clears the building corner when both are ``d`` from the conflict point.
    """
    lane, edge = 1.6, 3.2 + setback
    d = (edge + lane) * 2 + 2.4              # symmetric approach, observer at car centre
    stop = speed * (0.25 + 0.3) + speed ** 2 / 16 + 2.4 + 2.0
    return d < stop


@pytest.mark.parametrize("speed,setback,crash", [(20.0, 1.0, True), (17.0, 1.0, True), (8.0, 20.0, False), (11.0, 20.0, False)])
def test_local_sensing_fails_where_sight_distance_says(speed, setback, crash):
    assert _sight_limited(speed, setback) == crash
    hits = n = 0
    for s in SEEDS:
        r = run("local", s, scenario__speed=speed, scenario__setback=setback, scenario__maneuvers="straight",
                   scenario__other="violator", scenario__offset_range=0.3)
        n += r["hazard"]
        hits += r["crashed"] and r["hazard"]
    assert n > 30 and (hits / n > 0.5 if crash else hits / n < 0.05), (hits, n)


def test_v2v_prevents_what_local_sensing_cannot():
    out = {arm: sum(run(arm, s, scenario__speed=17.0, scenario__setback=1.0)["crashed"] for s in SEEDS)
           for arm in ("local", "v2v")}
    assert out["local"] >= 4 and out["v2v"] == 0, out


def test_sumo_confirms_our_collisions():
    """Both detectors agree, except that SUMO may miss grazes shallower than 10 cm."""
    for s in SEEDS:
        r = simulate(Config(seed=s, arm="none"), trace=True)
        if bool(r.truth.collisions) != bool(r.sumo_pairs):
            assert r.truth.collisions, f"seed {s}: SUMO saw a collision we missed"
            depth = min(float(sat_gap(b["x"] - a["x"], b["y"] - a["y"], a["h"], 2.4, 0.9, b["h"], 2.4, 0.9))
                        for _, (a, b) in ((t, f) for t, f in r.trace if len(f) == 2))
            assert depth > -0.1, (s, depth)
