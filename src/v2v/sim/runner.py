"""Runs one simulation: moves information between SUMO, the environment models and the agents."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from v2v import rng
from v2v.agent.agent import Agent, AgentSetup, OwnState
from v2v.agent.messages import STATUS, Message
from v2v.agent.policy import State
from v2v.agent.predictor import EgoPlan
from v2v.agent.tracker import Track
from v2v.config import Config, GnssConfig
from v2v.env.channel import Channel
from v2v.env.gnss import Gnss
from v2v.env.sensor import Sensor
from v2v.scenarios import build_scene
from v2v.scenarios.base import Scene, Spawn
from v2v.sim.actuator import Actuator
from v2v.sim.backend import Backend, buildings_array
from v2v.sim.groundtruth import GroundTruth
from v2v.sim.network import build_network

CRASH_DECEL = 6.0       # m/s^2, wrecks slide to a halt
CLEAR_WRECK = 4.0       # s until wrecks are removed from the traffic grid


@dataclass
class Car:
    index: int
    spawn: Spawn
    agent: Agent
    actuator: Actuator
    gnss: Gnss
    speed: float
    radio: bool
    wreck_v: float | None = None
    state: State = State.NORMAL
    entered: float = 0.0
    crashed_at: float = 0.0
    braking: bool = False

    @property
    def vid(self) -> str:
        return f"v{self.index}"


@dataclass
class Warning_:
    """Start of one warning episode."""

    t: float
    car: int
    ttc: float
    source: str
    age: float
    false: bool            # perfect information would not have warned


@dataclass
class Result:
    config: Config
    meta: dict
    duration: float
    truth: GroundTruth
    hazard_t: float | None
    warnings: list[Warning_] = field(default_factory=list)
    brakes: list[tuple[float, int]] = field(default_factory=list)   # onset of firm braking
    ages: list[float] = field(default_factory=list)
    vehicle_km: float = 0.0
    vehicle_hours: float = 0.0
    lost_time: float = 0.0
    completed: int = 0
    encounters: int = 0
    delivery_ratio: float = math.nan
    packets_sent: int = 0
    timed_out: bool = False
    sumo_pairs: set = field(default_factory=set)
    trace: list | None = None
    packets: list | None = None
    scene: Scene | None = None


class Runner:
    def __init__(self, cfg: Config, gui: bool = False, use_traci: bool = False, trace: bool = False,
                 observer=None, delay_ms: int = 50):
        if cfg.scenario.name == "traffic" and cfg.dt < 0.1:
            cfg = cfg.with_({"dt": 0.1})       # large scenario; E0 checks that this does not change results
        self.cfg, self.observer = cfg, observer
        self.scene = build_scene(cfg)
        sc, seed = self.scene, cfg.seed
        self.backend = Backend(build_network(sc.spec), cfg.dt, cfg.vehicle.length, cfg.vehicle.width, gui,
                               use_traci, sc.spec.buildings, delay_ms)
        walls = buildings_array(sc.spec.buildings)
        self.sensor = Sensor(cfg.sensor, seed, walls)
        self.channel = Channel(cfg.radio, seed, walls, sc.streets, cfg.beacon.rate_hz, log=trace or observer is not None)
        self.sensor_every = max(1, round(cfg.sensor.period / cfg.dt))
        self.cars: dict[int, Car] = {}
        self.pending = list(enumerate(sc.spawns))
        self.result = Result(cfg, sc.meta, 0.0, GroundTruth(), sc.hazard_t, trace=[] if trace else None, scene=sc)
        self._meet: set[tuple[int, int, str]] = set()

    # -- set-up -----------------------------------------------------------------
    def _spawn(self, i: int, sp: Spawn, t: float) -> None:
        cfg = self.cfg
        gnss = GnssConfig(bias_std=0, white_std=0, speed_std=0) if cfg.arm == "oracle" else cfg.gnss
        radio = cfg.arm == "v2v" and rng.uniform(cfg.seed, "adoption", i) < cfg.adoption
        policy = cfg.policy
        if sp.follow_headway is not None:
            policy = policy.model_copy(update={"idm_headway": sp.follow_headway})
        reaction = policy.reaction_median * math.exp(policy.reaction_log_sd * rng.normal(cfg.seed, "reaction", i))
        setup = AgentSetup(i, sp.edges, sp.front_s, sp.cruise, sp.max_decel,
                           math.hypot(gnss.bias_std, gnss.white_std) if gnss.claimed_std is None else gnss.claimed_std,
                           rng.uniform(cfg.seed, "phase", i), reaction, radio, sp.compliant and cfg.arm != "none")
        agent = Agent(setup, self.scene.map, cfg.vehicle, cfg.sensor, cfg.beacon, policy)
        act = Actuator(cfg.dt, cfg.vehicle.max_accel, sp.max_decel, cfg.vehicle.brake_dead_time, cfg.vehicle.brake_tau)
        self.cars[i] = Car(i, sp, agent, act, Gnss(gnss, cfg.seed, i, cfg.dt), sp.speed, radio, entered=t)
        self.backend.add(f"v{i}", sp.edges, sp.front_s, sp.speed)

    def _enter(self, t: float, fronts: dict[int, tuple[float, float]]) -> None:
        waiting = []
        blocked = set()
        for i, sp in self.pending:
            if sp.t > t + 1e-9:
                waiting.append((i, sp))
                continue
            if self.scene.hazard_t is None and self.scene.duration > 40:       # traffic: wait for a gap
                x, y = (float(q) for q in self.scene.map.route(sp.edges).path.at(sp.front_s))
                near = any(math.hypot(a - x, b - y) < 12 + 1.5 * sp.speed for a, b in fronts.values())
                if near or sp.edges[0] in blocked:
                    waiting.append((i, sp))
                    blocked.add(sp.edges[0])
                    continue
                blocked.add(sp.edges[0])
            self._spawn(i, sp, t)
        self.pending = waiting

    # -- main loop --------------------------------------------------------------
    def run(self) -> Result:
        cfg, res, dt = self.cfg, self.result, self.cfg.dt
        L, W = cfg.vehicle.length, cfg.vehicle.width
        tick, fronts, crash_t = 0, {}, None
        self._enter(0.0, fronts)
        self.backend.step()                       # inserts the first cars; they also move one step
        try:
            while True:
                tick += 1
                t = tick * dt
                present = set(self.backend.present())
                missing = [c.vid for c in self.cars.values() if c.vid not in present and t - c.entered <= dt * 1.5]
                if missing:
                    raise RuntimeError(f"SUMO did not insert {missing} at t={t:.2f} s (seed {cfg.seed})")
                for i in [i for i, c in self.cars.items() if c.vid not in present and t - c.entered > 1.0]:
                    c = self.cars.pop(i)
                    res.completed += c.wreck_v is None
                boxes, speeds, fronts = {}, {}, {}
                for i, c in self.cars.items():
                    if c.vid not in present:
                        continue
                    x, y, h, v = self.backend.state(c.vid)
                    fronts[i] = (x, y)
                    boxes[i] = (x - L / 2 * math.cos(h), y - L / 2 * math.sin(h), h, L / 2, W / 2)
                    speeds[i] = v
                for hit in res.truth.update(t, boxes, speeds):
                    a, b = self.cars[hit.a], self.cars[hit.b]
                    a.wreck_v = b.wreck_v = (speeds[hit.a] + speeds[hit.b]) / 2
                    crash_t = t if crash_t is None else crash_t
                    a.crashed_at = b.crashed_at = t
                res.sumo_pairs |= self.backend.sumo_collisions()
                if tick % 10 == 0:
                    self._count_encounters(boxes)

                inbox = self._perfect(t, boxes, speeds) if cfg.arm == "oracle" else self.channel.deliver(t)
                radios = {i: (boxes[i][0], boxes[i][1]) for i in boxes if self.cars[i].radio}
                scan = tick % self.sensor_every == 0
                frame = []
                for i in boxes:
                    c, b = self.cars[i], boxes[i]
                    gx, gy, gv = c.gnss.fix(tick, b[0], b[1], speeds[i])
                    looking = scan and cfg.arm in ("local", "v2v") and c.agent.setup.avoidance
                    seen = self.sensor.scan(i, tick, boxes, speeds) if looking else None
                    out = c.agent.step(t, OwnState(gx, gy, b[2], gv, c.actuator.accel), seen, inbox.get(i, []))
                    for data in out.packets:
                        self.channel.broadcast(t, i, data, radios)
                    self._apply(t, c, out, boxes, speeds)
                    if res.trace is not None or self.observer:
                        frame.append(self._snapshot(c, b, speeds[i], out))
                res.vehicle_hours += len(boxes) * dt / 3600
                res.vehicle_km += sum(speeds.values()) * dt / 1000
                res.lost_time += sum((1 - speeds[i] / self.cars[i].spawn.cruise) * dt for i in boxes)
                if res.trace is not None:
                    res.trace.append((t, frame))
                if self.observer:
                    self.observer(self, t, frame)
                self._enter(t, fronts)
                self.backend.step()
                if self._finished(t, speeds, crash_t):
                    break
        finally:
            self.backend.close()
        res.duration = t
        res.delivery_ratio = self.channel.delivery_ratio
        res.packets_sent = sum(self.channel.sent.values())
        res.packets = self.channel.events
        return res

    def _apply(self, t, c: Car, out, boxes, speeds) -> None:
        """Turn the agent's request into motion, unless the scenario or a crash overrides it."""
        accel, attentive = out.accel, c.spawn.compliant and c.wreck_v is None
        s = c.agent.s
        for k, crossing in enumerate(c.agent.route.crossings):
            if k in c.spawn.distracted_at and crossing.entry - 60 < s < crossing.exit and out.decision:
                accel, attentive = c.agent.nominal, False
        forced = c.spawn.script(t, speeds[c.index]) if c.spawn.script else None
        if forced is not None:
            accel, attentive = forced, False
        if c.wreck_v is not None:
            c.wreck_v = max(0.0, c.wreck_v - CRASH_DECEL * self.cfg.dt)
            c.speed = c.wreck_v
            self.backend.command(c.vid, c.speed)
            if self.cfg.scenario.name == "traffic" and t - c.crashed_at > CLEAR_WRECK:
                self.backend.remove(c.vid)
            c.state = State.NORMAL
            return
        d = out.decision
        if d is not None and attentive:
            if d.state >= State.WARN and c.state < State.WARN and d.threat is not None:
                th = d.threat
                self.result.warnings.append(Warning_(t, c.index, th.ttc, th.track.source, th.track.age,
                                                     self._would_not_warn(c, boxes, speeds)))
            if accel <= -2.9 and not c.braking:
                self.result.brakes.append((t, c.index))
            c.braking = accel <= -2.9 or (c.braking and accel < -0.5)
        c.state = d.state if d is not None and attentive else State.NORMAL
        ages = [t - m.t for m in c.agent.tracker.remote.values()]
        if ages and self.cfg.arm == "v2v":
            self.result.ages.append(sum(ages) / len(ages))
        c.speed = c.actuator.step(speeds[c.index], accel)
        self.backend.command(c.vid, c.speed)

    # -- reference with perfect information -------------------------------------
    def _perfect_track(self, i, boxes, speeds) -> Track:
        b, c = boxes[i], self.cars[i]
        cr = c.agent.route.next_crossing(c.agent.s)
        return Track(b[0], b[1], b[2], speeds[i], c.actuator.accel, 2 * b[3], 2 * b[4], 0.0, "truth", 0.0, i,
                     cr.movement.turn if cr else "s")

    def _would_not_warn(self, c: Car, boxes, speeds) -> bool:
        """False-warning test: the same predictor, fed the truth, sees no conflict at all."""
        a = c.agent
        near = [self._perfect_track(i, boxes, speeds) for i in boxes if i != c.index]
        cr = a.route.next_crossing(a.s)
        floor = cr.movement.speed if cr and cr.movement.speed < a.setup.cruise else 0.0
        plan = EgoPlan(a.s, speeds[c.index], a.nominal, a.setup.cruise, floor, a.setup.max_decel, a.response,
                       a.vehicle.length, a.vehicle.width)
        return all(th.required_decel < 1.0 for th in a.predictor.assess(plan, near)[0])

    def _perfect(self, t, boxes, speeds) -> dict[int, list[bytes]]:
        """The oracle arm: everybody's true state, now, with no radio in between."""
        packets = {}
        for i, b in boxes.items():
            tr = self._perfect_track(i, boxes, speeds)
            packets[i] = Message(STATUS, 0, i, t, b[0], b[1], speeds[i], b[2], tr.accel, tr.length, tr.width, 0.01,
                                 tr.turn, tr.accel < -0.5, False).encode()
        return {i: [p for k, p in packets.items() if k != i] for i in boxes}

    # -- bookkeeping ------------------------------------------------------------
    def _count_encounters(self, boxes) -> None:
        """A pair counts once per junction when both are within 40 m of it on different approaches."""
        for k, (jx, jy) in enumerate(self.scene.streets.junctions):
            here = [i for i, b in boxes.items() if math.hypot(b[0] - jx, b[1] - jy) < 40]
            for n, i in enumerate(here):
                for j in here[n + 1:]:
                    if abs(math.sin(boxes[i][2] - boxes[j][2])) > 0.7:
                        self._meet.add((min(i, j), max(i, j), str(k)))
        self.result.encounters = len(self._meet)

    def _snapshot(self, c: Car, b, v, out) -> dict:
        d = out.decision
        th = d.threat if d else None
        state = int(c.state)
        if d is None or not c.spawn.compliant or c.spawn.script:         # show a scripted stop as braking
            state = max(state, 2 if c.actuator.accel < -2.9 and c.wreck_v is None and state == 0 else 0)
        return {"id": c.index, "x": b[0], "y": b[1], "h": b[2], "v": v, "a": c.actuator.accel, "state": state,
                "ttc": th.ttc if th else math.inf, "need": th.required_decel if th else 0.0,
                "threat": th.track.sender if th else -1, "source": th.track.source if th else "",
                "age": th.track.age if th else math.nan, "wreck": c.wreck_v is not None, "radio": c.radio,
                "compliant": c.spawn.compliant}

    def _finished(self, t: float, speeds, crash_t) -> bool:
        name, sc = self.cfg.scenario.name, self.scene
        if t >= sc.duration - 1e-9:
            self.result.timed_out = name == "intersection"
            return True
        if name == "intersection":
            if crash_t is not None:
                return t > crash_t + 1.0
            return all(c.agent.s > c.agent.route.crossings[0].exit + 8 for c in self.cars.values())
        if name == "braking":
            return t > sc.settle_t and not sc.meta["mild"] and all(v < 0.05 for v in speeds.values())
        return False


def simulate(cfg: Config, **kw) -> Result:
    return Runner(cfg, **kw).run()
