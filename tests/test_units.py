import math

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from v2v import rng
from v2v.agent.driver import HumanDriver
from v2v.agent.messages import Message
from v2v.agent.policy import Policy, State
from v2v.agent.predictor import Threat
from v2v.agent.tracker import Track, Tracker, extrapolate
from v2v.config import Config, PolicyConfig, RadioConfig
from v2v.env.channel import Channel, Streets
from v2v.env.sensor import Detection
from v2v.geometry import box_distance, overlap, sat_gap, segments_blocked
from v2v.metrics.stats import bootstrap, holm, mcnemar, wilson
from v2v.sim.actuator import Actuator

coord = st.floats(-20, 20)
box = st.tuples(coord, coord, st.floats(-3.1, 3.1), st.floats(0.5, 5), st.floats(0.5, 3))


# -- geometry ------------------------------------------------------------------
@given(box, box)
def test_gap_and_distance_are_consistent(a, b):
    gap = float(sat_gap(b[0] - a[0], b[1] - a[1], a[2], a[3], a[4], b[2], b[3], b[4]))
    d = box_distance(a, b)
    assert d == pytest.approx(box_distance(b, a), abs=1e-9)
    assert (d == 0) == overlap(a, b) or abs(gap) < 1e-9
    assert gap <= d + 1e-9                         # the predictor never overestimates clearance


def test_box_distance_known_values():
    car = (0, 0, 0, 2.4, 0.9)
    assert box_distance(car, (10, 0, 0, 2.4, 0.9)) == pytest.approx(5.2)
    assert box_distance(car, (7.8, 5.8, 0, 2.4, 0.9)) == pytest.approx(5.0)       # 3-4-5 corner to corner
    assert box_distance(car, (4, 0, math.pi / 2, 2.4, 0.9)) == pytest.approx(0.7)


def test_line_of_sight():
    wall = np.array([[5.0, 0, 0, 1, 1]])
    pts = np.array([[10.0, 0], [10, 5], [3, 0], [5, 0]])
    assert segments_blocked((0, 0), pts, wall).tolist() == [True, False, False, True]
    assert not segments_blocked((0, 0), pts, np.empty((0, 5))).any()


# -- randomness ----------------------------------------------------------------
def test_keyed_draws_are_reproducible_and_uniform():
    u = np.array([rng.uniform(1, "x", i) for i in range(20000)])
    assert rng.uniform(1, "x", 5) == u[5] and rng.uniform(2, "x", 5) != u[5] != rng.uniform(1, "y", 5)
    assert abs(u.mean() - 0.5) < 0.01 and abs(u.var() - 1 / 12) < 0.003
    z = np.array([rng.normal2(1, "z", i) for i in range(20000)]).ravel()
    assert abs(z.mean()) < 0.02 and abs(z.std() - 1) < 0.02


# -- messages ------------------------------------------------------------------
@given(st.floats(-3000, 3000), st.floats(-3000, 3000), st.floats(0, 70), st.floats(-3.14, 3.14), st.floats(-12, 5),
       st.floats(0, 4000), st.booleans(), st.booleans(), st.sampled_from("?slr"))
def test_message_round_trip(x, y, v, h, a, t, br, yl, turn):
    m = Message(0, 9, 4, t, x, y, v, h, a, 4.8, 1.8, 0.5, turn, br, yl)
    d = Message.decode(m.encode())
    assert abs(d.x - x) <= 0.0051 and abs(d.y - y) <= 0.0051 and abs(d.speed - v) <= 0.0101
    assert abs(math.remainder(d.heading - h, 2 * math.pi)) <= math.radians(0.0064)
    assert abs(d.accel - a) <= 0.0051 and abs(d.t - t) <= 0.00051
    assert (d.sender, d.seq, d.turn, d.braking, d.yielding) == (4, 9, turn, br, yl)


def test_corrupt_messages_are_rejected():
    data = Message(0, 9, 4, 1, 2, 3, 4, 0, 0, 4.8, 1.8, 0.5, "s", False, False).encode()
    for i in range(len(data)):
        assert Message.decode(data[:i] + bytes([data[i] ^ 0x10]) + data[i + 1:]) is None
    assert Message.decode(data[:-1]) is None and Message.decode(b"") is None


# -- channel -------------------------------------------------------------------
def _channel(**kw):
    return Channel(RadioConfig(**kw), 3, np.empty((0, 5)), Streets(), 10)


@pytest.mark.parametrize("loss,burst", [(0.3, 1), (0.6, 1), (0.3, 5), (0.6, 10), (0.9, 20)])
def test_loss_rate_and_burst_length(loss, burst):
    ch = _channel(loss=loss, burst_length=burst)
    lost = np.array([ch._dropped(1, 2, k) for k in range(150_000)])
    assert lost.mean() == pytest.approx(loss, abs=0.03)
    edges = np.flatnonzero(np.diff(np.r_[0, lost.astype(int), 0]))
    runs = edges[1::2] - edges[::2]
    assert runs.mean() == pytest.approx(burst if burst > 1 else 1 / (1 - loss), rel=0.08)


def test_losses_are_nested_across_rates():
    lost = {p: {k for k in range(2000) if _channel(loss=p)._dropped(1, 2, k)} for p in (0.1, 0.3, 0.7)}
    assert lost[0.1] < lost[0.3] < lost[0.7]


def test_delay_and_range():
    ch = _channel(delay=0.12, jitter=0.1, range=100)
    for k in range(200):
        ch.broadcast(k, 0, b"m%d" % k, {0: (0, 0), 1: (50, 0), 2: (150, 0)})
    assert ch.stats["range"] == 200 and ch.stats["ok"] == 200
    lags = np.array([a - int(d[1:]) for a, _, rx, d in ch.queue])
    assert lags.min() >= 0.12 - 1e-9 and lags.max() <= 0.22 + 1e-9 and lags.mean() == pytest.approx(0.17, abs=0.01)
    assert ch.deliver(0.1) == {} and ch.deliver(0.23) == {1: [b"m0"]}


def test_corner_loss_matches_published_formula():
    ch = Channel(RadioConfig(model="physical"), 0, np.empty((0, 5)), Streets(((0, 0),), 23.0, 11.5), 10)
    lam = 299.792458 / 5900
    want = 3.75 + 10 * math.log10((30 ** 0.957 / (11.5 * 23.0) ** 0.81 * 4 * math.pi * 40 / lam) ** 2.69)
    assert ch._corner_loss((-30, 0), (0, 40), lam) == pytest.approx(want)
    assert ch._corner_loss((-30, 0), (50, 40), lam) == math.inf          # no single corner joins them
    at, beyond = ch._corner_loss((-30, 0), (0, 180), lam), ch._corner_loss((-30, 0), (0, 360), lam)
    assert beyond - at == pytest.approx(2 * 26.9 * math.log10(2))        # doubled slope past the break


# -- tracking ------------------------------------------------------------------
def _msg(t, x, v=10.0, a=0.0, sender=1, sd=0.5):
    return Message(0, 0, sender, t, x, 0.0, v, 0.0, a, 4.8, 1.8, sd, "s", False, False)


def test_late_and_reordered_packets():
    tr = Tracker(0.2, 0.2, 3, 3.0, True)
    tr.add_message(_msg(1.0, 10.0))
    tr.add_message(_msg(0.5, 5.0))                 # older: must be ignored
    (k,) = tr.tracks(1.4)
    assert k.x == pytest.approx(14.0) and k.age == pytest.approx(0.4)
    assert tr.tracks(4.1) == []                    # stale
    raw = Tracker(0.2, 0.2, 3, 3.0, False)
    raw.add_message(_msg(1.0, 10.0))
    assert raw.tracks(1.4)[0].x == 10.0            # no compensation: taken at face value


def test_extrapolation_never_reverses():
    assert extrapolate(10, -5, 10) == (pytest.approx(10.0), 0.0)
    assert extrapolate(10, -5, 1) == (pytest.approx(7.5), pytest.approx(5.0))


def test_local_confirmation_fusion_and_acceleration():
    tr = Tracker(0.2, 0.2, 3, 3.0, True)
    g, x, v = np.random.default_rng(0), 20.0, 15.0
    for k in range(15):
        t = k * 0.1
        tr.add_detections(t, 0, 0, [Detection(x + g.normal(0, .2), g.normal(0, .2), 0, v + g.normal(0, .2), 4.8, 1.8)])
        assert len(tr.tracks(t)) == (k >= 2)
        x += v * 0.1 - 0.02; v -= 0.4              # 4 m/s^2 braking
    (k,) = tr.tracks(1.4)
    assert k.source == "local" and k.accel == pytest.approx(-4, abs=1.5)
    tr.add_message(_msg(1.4, x - v * 0.1, v, -4.0, sender=7))
    (k,) = tr.tracks(1.4)
    assert (k.source, k.sender) == ("fused", 7) and k.accel == pytest.approx(-4)
    tr.add_message(_msg(1.4, 60, 15, sender=8))
    assert len(tr.tracks(1.4)) == 2                # a different car stays separate


# -- policy and driver -----------------------------------------------------------
def _threat(need, give_way=True, helps=True):
    return Threat(Track(0, 0, 0, 0, 0, 4.8, 1.8, 0, "local", 0), 2.0, 0.0, need, give_way, False, helps)


def test_policy_states_and_hysteresis():
    p = Policy(PolicyConfig(warn_decel=2, brake_decel=3, priority_brake_decel=4.5), 8.0)
    def go(t, *th):
        return p.decide(t, 12.0, 0.0, list(th), True)
    assert go(0, _threat(1)).state == State.NORMAL
    assert go(.1, _threat(2)).state == State.WARN
    assert go(.2, _threat(4, give_way=False)).state == State.WARN       # right of way: hold back longer
    d = go(.3, _threat(3))
    assert d.state == State.BRAKE and -8 < d.accel <= -3 and d.yielding
    assert go(.4, _threat(1)).state == State.BRAKE                      # not over until the conflict is gone
    assert go(.5, _threat(math.inf)).accel == -8
    assert go(.6).state == State.EMERGENCY and go(1.1).state == State.NORMAL


def test_human_reacts_late_and_forgets():
    h = HumanDriver(1.2, 6)
    assert [h.command(t, True, 0.5) for t in (0, 1.1, 1.3)] == [0.5, 0.5, -6]
    assert h.command(1.4, False, 0.5) == 0.5 and h.command(1.5, True, 0.5) == 0.5


def test_actuator_stopping_distance():
    act, v, d = Actuator(0.01, 2, 8, 0.1, 0.15), 20.0, 0.0
    while v > 0:
        w = act.step(v, -99)
        d += (v + w) / 2 * 0.01
        v = w
    assert d == pytest.approx(20 * 0.25 + 20 ** 2 / 16, rel=0.01)       # lag distance + v^2 / 2a


# -- configuration and statistics ------------------------------------------------
def test_config_overrides():
    c = Config().with_({"radio.loss": 0.5})
    assert c.radio.loss == 0.5 and c.digest() != Config().digest()
    with pytest.raises(KeyError):
        Config().with_({"radio.typo": 1})


def test_statistics_against_known_values():
    p, lo, hi = wilson(10, 100)
    assert (p, round(lo, 4), round(hi, 4)) == (0.1, 0.0552, 0.1744)
    a, b = [1] * 9 + [0] * 11, [0] * 8 + [1] * 1 + [1] * 1 + [0] * 10
    assert mcnemar(a, b)[:2] == (8, 1) and mcnemar(a, b)[2] == pytest.approx(2 * 10 / 512)
    assert holm([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])
    m, lo, hi = bootstrap(np.random.default_rng(0).normal(1, 1, 400))
    assert lo < 1 < hi and hi - lo == pytest.approx(2 * 1.96 / 20, rel=0.15)
