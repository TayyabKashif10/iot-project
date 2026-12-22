"""One car's on-board computer.

Everything it learns arrives through :meth:`Agent.step`: its own instruments,
its own sensor's detections, and raw bytes from its own radio. It returns an
acceleration request and bytes to broadcast. It has no reference to the
simulator, the channel or any other agent; ``tests/test_isolation.py`` checks this.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from v2v.agent.driver import HumanDriver, cruise_accel, follow_accel
from v2v.agent.messages import HARD_BRAKING, STATUS, Message
from v2v.agent.policy import Decision, Policy, State
from v2v.agent.predictor import EgoPlan, Predictor
from v2v.agent.tracker import Tracker
from v2v.config import BeaconConfig, PolicyConfig, SensorConfig, VehicleConfig
from v2v.geometry import wrap
from v2v.roadmap import RoadMap


@dataclass(frozen=True)
class OwnState:
    """Readings from the car's own instruments."""

    x: float                 # estimated centre position
    y: float
    heading: float
    speed: float
    accel: float


@dataclass
class Output:
    accel: float
    packets: list[bytes] = field(default_factory=list)
    decision: Decision | None = None
    tracks: list = field(default_factory=list)


@dataclass(frozen=True)
class AgentSetup:
    ident: int
    edges: tuple[str, ...]
    front_s: float
    cruise: float
    max_decel: float
    pos_std: float           # what the receiver claims about its own accuracy
    beacon_phase: float      # 0..1, desynchronises broadcasts
    reaction: float          # s, for warn mode
    has_radio: bool = True
    avoidance: bool = True   # False in the "none" arm


class Agent:
    def __init__(self, setup: AgentSetup, roadmap: RoadMap, vehicle: VehicleConfig, sensor: SensorConfig,
                 beacon: BeaconConfig, policy: PolicyConfig):
        self.id, self.setup = setup.ident, setup
        self.vehicle, self.beacon, self.cfg = vehicle, beacon, policy
        self.route = roadmap.route(setup.edges)
        self.s = setup.front_s
        self.tracker = Tracker(sensor.pos_std, sensor.speed_std, sensor.confirm_frames, beacon.stale_after,
                               beacon.compensate_delay)
        self.predictor = Predictor(policy, roadmap, self.route)
        self.policy = Policy(policy, setup.max_decel)
        self.human = HumanDriver(setup.reaction, min(policy.driver_decel, setup.max_decel))
        self.response = vehicle.brake_dead_time + vehicle.brake_tau
        if policy.response == "warn":
            self.response += policy.reaction_median      # warnings must allow for the human
        self.last_t: float | None = None
        self.seq = 0
        self.next_beacon: float | None = None
        self.last_sent: tuple | None = None              # (t, x, y, heading, speed)
        self.alerted = False
        self.nominal = 0.0
        self.next_decision = -math.inf
        self.stuck_since: float | None = None            # standoff: both cars stopped, each blocking the other
        self.creeping = False
        self.held: tuple = (0.0, None, [])               # last command, decision and tracks

    def step(self, t: float, own: OwnState, detections, inbox: list[bytes]) -> Output:
        """One Sense -> Exchange -> Predict -> Act cycle. ``detections`` is None between sensor frames."""
        dt = 0.0 if self.last_t is None else t - self.last_t
        self.last_t = t
        self._localise(own, dt)
        s, v, veh = self.s, own.speed, self.vehicle

        if detections is not None:
            x, y, _ = self.route.path.body(s, veh.length)
            self.tracker.add_detections(t, float(x), float(y), detections)
        for data in inbox:
            m = Message.decode(data)
            if m is not None and m.sender != self.id:
                self.tracker.add_message(m)

        crossing = self.route.next_crossing(s)
        if t >= self.next_decision - 1e-9:
            self.next_decision = t + self.cfg.period
            self.held = self._decide(t, s, v, crossing)
        accel, decision, tracks = self.held
        packets = self._broadcast(t, own, crossing, decision) if self.setup.has_radio else []
        return Output(accel, packets, decision, tracks)

    def _decide(self, t: float, s: float, v: float, crossing) -> tuple:
        veh = self.vehicle
        nominal = cruise_accel(self.route, s, v, self.setup.cruise, veh.max_accel, veh.comfort_decel,
                               self.cfg.cautious_speed)
        decision, tracks = None, []
        if self.setup.avoidance:
            tracks = self.tracker.tracks(t)
            floor = crossing.movement.speed if crossing and crossing.movement.speed < self.setup.cruise else 0.0
            if self.cfg.cautious_speed is not None and crossing:
                floor = min(floor or math.inf, self.cfg.cautious_speed)
            plan = EgoPlan(s, v, nominal, self.setup.cruise, floor, self.setup.max_decel, self.response,
                           veh.length, veh.width)
            threats, lead = self.predictor.assess(plan, tracks)
            if lead is not None:
                nominal = min(nominal, follow_accel(v, lead[0], lead[1], self.setup.cruise, self.cfg.idm_headway,
                                                    self.cfg.idm_gap, veh.max_accel, veh.comfort_decel))
            before_line = crossing is None or s < crossing.entry
            decision = self.policy.decide(t, v, nominal, threats, before_line)
            accel = decision.accel = self._break_standoff(t, plan, tracks, decision)
            if self.cfg.response == "warn":
                accel = self.human.command(t, decision.state >= State.WARN, nominal)
        else:
            accel = nominal
        self.nominal = nominal
        return accel, decision, tracks

    def _break_standoff(self, t: float, plan: EgoPlan, tracks: list, d: Decision) -> float:
        """Two stopped cars waiting for each other: the one with right of way edges past, slowly.

        If its way is physically blocked it stays put, and the other car tries two seconds later.
        """
        th = d.threat
        if th is None or th.leader or th.track.speed > 2 * self.cfg.creep_speed:
            self.stuck_since, self.creeping = None, False
            return d.accel
        if plan.v < 0.3 and th.track.speed < 0.3 and d.accel <= 0:
            self.stuck_since = t if self.stuck_since is None else self.stuck_since
            self.creeping |= t - self.stuck_since >= self.cfg.creep_after + 2.0 * th.must_yield
        if not self.creeping:
            return d.accel
        push = min(1.0, (self.cfg.creep_speed - plan.v) / 0.5)
        slow = replace(plan, nominal=push, cruise=self.cfg.creep_speed, floor=self.cfg.creep_speed)
        blocked = any(q.required_decel > 0 for q in self.predictor.assess(slow, tracks, tight=True)[0])
        return -self.cfg.brake_decel if blocked else push

    def _localise(self, own: OwnState, dt: float) -> None:
        """Position along our route: odometry, gently corrected by satellite fixes."""
        half = self.vehicle.length / 2
        fx, fy = own.x + half * math.cos(own.heading), own.y + half * math.sin(own.heading)
        guess = self.s + own.speed * dt
        fix, _ = self.route.path.project(fx, fy, guess - 25, guess + 25)
        new = float(guess + (0.05 if dt > 0 else 1.0) * (fix - guess))
        if dt > 0:
            push = new - guess
            self.tracker.shift(push * math.cos(own.heading), push * math.sin(own.heading))
        self.s = new

    def _broadcast(self, t: float, own: OwnState, crossing, decision: Decision | None) -> list[bytes]:
        kinds = []
        if self.beacon.policy == "etsi":
            if self._etsi_due(t, own):
                kinds.append(STATUS)
        else:
            period = 1.0 / self.beacon.rate_hz
            if self.next_beacon is None:
                self.next_beacon = t + self.setup.beacon_phase * period
            if t >= self.next_beacon - 1e-9:
                kinds.append(STATUS)
                self.next_beacon += period
        hard = own.accel < -4.0
        if self.beacon.event_triggered and hard and not self.alerted:
            kinds = [HARD_BRAKING]
        self.alerted = hard
        out = []
        for kind in kinds:
            out.append(Message(kind, self.seq, self.id, t, own.x, own.y, own.speed, own.heading, own.accel,
                               self.vehicle.length, self.vehicle.width, self.setup.pos_std,
                               crossing.movement.turn if crossing else "s", own.accel < -0.5,
                               bool(decision and decision.yielding)).encode())
            self.seq += 1
            self.last_sent = (t, own.x, own.y, own.heading, own.speed)
        return out

    def _etsi_due(self, t: float, own: OwnState) -> bool:
        """ETSI EN 302 637-2 clause 6.1.3: 100 ms to 1 s, sooner when the car's state changes."""
        if self.last_sent is None:
            return t >= self.setup.beacon_phase * 1.0
        t0, x, y, h, v = self.last_sent
        if t - t0 >= 1.0 - 1e-9:
            return True
        return t - t0 >= 0.1 - 1e-9 and (abs(wrap(own.heading - h)) > math.radians(4)
                                         or math.hypot(own.x - x, own.y - y) > 4 or abs(own.speed - v) > 0.5)
