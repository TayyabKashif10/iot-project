"""The live view must survive a crash whose wreck is cleared from the road."""

from v2v.cli import demo_config
from v2v.sim.runner import simulate
from v2v.viz.gui_overlay import Overlay


def test_view_survives_cleared_wrecks(monkeypatch):
    monkeypatch.setattr(Overlay, "_camera", lambda *a: None)          # needs a window; everything else does not
    overlay = Overlay(log=False)
    result = simulate(demo_config("traffic", "local"), observer=overlay)
    assert result.truth.collisions
    assert result.duration > 59
