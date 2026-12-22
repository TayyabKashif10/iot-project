"""The agents are decentralised: their code cannot reach the simulator or each other."""

import ast
from pathlib import Path

import v2v.agent

ALLOWED = {"v2v.agent", "v2v.config", "v2v.geometry", "v2v.roadmap"}
STDLIB = {"math", "dataclasses", "enum", "struct", "binascii", "__future__", "numpy"}


def test_agent_code_imports_nothing_from_the_simulation():
    for f in Path(v2v.agent.__path__[0]).glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module] if isinstance(node, ast.ImportFrom) else []
            for n in names:
                assert n in STDLIB or any(n == a or n.startswith(a + ".") for a in ALLOWED), f"{f.name} imports {n}"


def test_agents_share_no_mutable_state():
    from v2v.config import Config
    from v2v.sim.runner import Runner
    r = Runner(Config(seed=1))
    r.run()
    a, b = (r.cars[i].agent for i in (0, 1))
    shared = {id(v) for v in vars(a).values()} & {id(v) for v in vars(b).values()}
    fixed = {id(v) for v in (a.vehicle, a.beacon, a.cfg, None, True, False)}
    names = [k for k, v in vars(a).items() if id(v) in shared - fixed and not isinstance(v, (int, float, str))]
    assert names == []
