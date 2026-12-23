"""Every choice in the menu must be a valid command."""

import itertools

import pytest

from v2v.cli import demo_config
from v2v.viz.launcher import ARMS, NETWORK, SCENARIOS, command


def settings_of(args):
    return [args[i + 1] for i, a in enumerate(args) if a == "--set"]


@pytest.mark.parametrize("scenario", SCENARIOS.values())
def test_all_choices_give_valid_settings(scenario):
    keys = [key for key, _ in NETWORK.values()]
    for arm in ARMS.values():
        for values in itertools.product(*(o.values() for _, o in NETWORK.values())):
            args = command("demo", scenario, arm, dict(zip(keys, values)))
            cfg = demo_config(scenario, arm, settings=settings_of(args))
            assert cfg.arm == arm
            if arm == "v2v" and values[1] is not None:
                assert cfg.radio.loss == values[1]
            if arm != "v2v":
                assert "--set" not in args


def test_video_with_changed_network_does_not_replace_the_normal_one():
    assert command("compare", "braking") == ["compare", "braking"]
    assert "--out" in command("compare", "braking", settings={"radio.loss": 0.5})
