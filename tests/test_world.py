import itertools
import math

import numpy as np
import pytest

from v2v.config import Config
from v2v.roadmap import must_yield
from v2v.scenarios import build_scene
from v2v.sim.runner import simulate


def cfg(name="intersection", arm="v2v", seed=1, **over):
    return Config(seed=seed, arm=arm).with_({"scenario.name": name} | {k.replace("__", "."): v for k, v in over.items()})


def positions(r):
    return [(c["x"], c["y"], c["v"]) for _, frame in r.trace for c in frame]


@pytest.mark.parametrize("name", ["intersection", "traffic"])
def test_right_of_way_is_unambiguous(name):
    ms = list(build_scene(cfg(name)).map.movements.values())
    for a, b in itertools.permutations(ms, 2):
        if a.junction == b.junction and a.from_edge != b.from_edge:
            for ia, ib in itertools.product((False, True), repeat=2):
                assert must_yield(a, b, ia, ib) != must_yield(b, a, ib, ia)


def test_map_matching_and_shared_intent():
    m = build_scene(cfg()).map
    r = m.route(("wc", "cn"))
    for s in np.arange(100, r.path.length - 60, 3.7):
        x, y, h = r.path.body(s, 4.8)
        hyps = m.hypotheses(float(x), float(y), float(h), 4.8, "l" if s < r.crossings[0].exit else "?")
        assert any(k.route.edges == r.edges or k.edge == "cn" for k in hyps), s
    assert len(m.hypotheses(-60, -1.6, 0, 4.8)) == 3 and len(m.hypotheses(-60, -1.6, 0, 4.8, "l")) == 1
    assert m.hypotheses(-60, 30, 0, 4.8) == []


def test_same_seed_same_run():
    a, b = (positions(simulate(cfg(seed=30), trace=True)) for _ in range(2))
    assert a == b != positions(simulate(cfg(seed=31), trace=True))


@pytest.mark.parametrize("name", ["intersection", "braking"])
def test_traci_equals_libsumo(name):
    a = simulate(cfg(name, seed=30), trace=True)
    b = simulate(cfg(name, seed=30), trace=True, use_traci=True)
    assert positions(a) == positions(b)


@pytest.mark.parametrize("name", ["intersection", "braking"])
def test_arms_start_identically(name):
    first = [simulate(cfg(name, arm), trace=True).trace[0][1] for arm in ("none", "local", "v2v", "oracle")]
    key = [[(c["x"], c["y"]) for c in f] for f in first]
    assert key[0] == key[1] == key[2] == key[3]


@pytest.mark.parametrize("name,n", [("intersection", 25), ("braking", 4)])
def test_total_loss_equals_local_only(name, n):
    for s in range(n):
        a = simulate(cfg(name, "local", s), trace=True)
        b = simulate(cfg(name, "v2v", s, radio__loss=1.0), trace=True)
        assert positions(a) == positions(b)


def test_observed_delivery_matches_setting():
    r = simulate(cfg("braking", radio__loss=0.4, radio__delay=0.2), trace=True)
    n = len(r.packets)
    assert n > 500 and r.delivery_ratio == pytest.approx(0.6, abs=4 * math.sqrt(0.24 / n))
    assert all(p.arrives - p.t == pytest.approx(0.2) for p in r.packets if p.arrives is not None)


def test_unequipped_cars_stay_silent():
    r = simulate(cfg("braking", adoption=0.0), trace=True)
    assert r.packets == []


@pytest.mark.parametrize("headway", [0.2, 0.4, 1.0])
def test_whole_platoon_exists_at_the_requested_gaps(headway):
    """SUMO silently delays cars it considers unsafe to insert; ours must all be there from the start."""
    r = simulate(cfg("braking", "none", scenario__headway=headway), trace=True)
    frame = r.trace[0][1]
    assert len(frame) == 5
    xs = sorted(c["x"] for c in frame)
    for gap in np.diff(xs) - 4.8:
        assert max(3.0, 0.69 * headway * r.meta["va"]) - 0.05 <= gap <= max(3.0, 1.31 * headway * r.meta["va"]) + 0.05


def test_traffic_with_distracted_drivers_runs_to_the_end():
    """Drivers switch between distracted and attentive while their computer still holds a warning."""
    r = simulate(cfg("traffic", seed=5001, scenario__duration=40.0, scenario__violation_prob=0.4, scenario__hazard_rate=4.0))
    assert r.duration == pytest.approx(40.0) and r.vehicle_km > 3


@pytest.mark.parametrize("arm,seed", [("oracle", 5119), ("v2v", 5022), ("v2v", 5090), ("v2v", 5119)])
def test_standoffs_are_resolved(arm, seed):
    """These runs once ended with both cars waiting for each other forever.

    Local-only cars can still stop nose to nose, where only reversing would help; those stay time-outs.
    """
    r = simulate(cfg(arm=arm, seed=seed))
    assert not r.timed_out and not r.truth.collisions


def test_results_do_not_depend_on_earlier_runs():
    """Lookups cached by one run must not change the next: every answer is a function of its cell alone."""
    from v2v.roadmap import RoadMap
    from v2v.sim.network import build_network
    net = build_network(build_scene(cfg()).spec)
    g = np.random.default_rng(0)
    asks = [(x, y, h) for x, y in g.uniform(-9, 9, (4000, 2)) for h in [g.uniform(-3.2, 3.2)]]
    look = lambda m, q: [(h.edge, h.movement and h.movement.to_edge, h.in_junction, h.front_s) for h in m.hypotheses(*q, 4.8)]
    a, b = RoadMap(net), RoadMap(net)
    first = [look(a, q) for q in asks]
    second = [look(b, q) for q in reversed(asks)][::-1]
    assert first == second
