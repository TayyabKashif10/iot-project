import json

import pytest

from v2v.experiments import SEED0, available, jobs, load


@pytest.mark.parametrize("exp", available())
def test_definitions_are_complete_and_valid(exp):
    spec = load(exp)
    assert spec["question"].strip().endswith("?") and len(spec["hypothesis"]) > 40
    work = jobs(spec, "full")                      # building every config validates every setting name
    assert len(work) > 500
    keys = [(json.dumps(l, sort_keys=True), c.seed) for l, c in work]
    assert len(set(keys)) == len(keys)


def test_evaluation_seeds_are_never_used_before_the_full_tier():
    for exp in available():
        assert min(c.seed for _, c in jobs(load(exp), "full")) >= SEED0["full"]
        for tier in ("smoke", "quick"):
            seeds = [c.seed for _, c in jobs(load(exp), tier)]
            assert all(5_000 <= s < SEED0["full"] for s in seeds)


def test_arms_of_an_experiment_differ_only_as_declared():
    by = {}
    for labels, c in jobs(load("E1"), "smoke"):
        by.setdefault((labels["block"], c.seed), {})[labels["variant"]] = c
    for arms in by.values():
        ref = arms["local"]
        for c in arms.values():
            assert (c.scenario, c.vehicle, c.sensor, c.gnss, c.radio) == (ref.scenario, ref.vehicle, ref.sensor, ref.gnss, ref.radio)


def test_impossible_burst_settings_are_dropped():
    cells = {(l.get("radio.loss"), l.get("radio.burst_length")) for l, _ in jobs(load("E4"), "smoke") if l["variant"] == "v2v"}
    assert (0.9, 10) in cells and (0.95, 10) not in cells and (1.0, 20) not in cells
