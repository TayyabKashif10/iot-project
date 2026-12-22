from v2v.config import Config
from v2v.scenarios import braking, intersection, traffic
from v2v.scenarios.base import Scene

BUILDERS = {"intersection": intersection.build, "braking": braking.build, "traffic": traffic.build}


def build_scene(cfg: Config) -> Scene:
    return BUILDERS[cfg.scenario.name](cfg)
