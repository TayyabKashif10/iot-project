"""Typed configuration. ``docs/parameters.md`` gives the source of every default."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class SensorConfig(_Model):
    range: float = 80.0              # m
    fov_deg: float = 360.0
    period: float = 0.1              # s
    confirm_frames: int = 3          # consecutive sightings before a track is trusted
    min_visible: float = 0.4         # fraction of centre + corners that must be in view
    pos_std: float = 0.2             # m
    speed_std: float = 0.2           # m/s
    heading_std_deg: float = 1.5


class GnssConfig(_Model):
    bias_std: float = 0.5            # m per axis, slowly varying (Gauss-Markov)
    bias_tau: float = 60.0           # s
    white_std: float = 0.1           # m
    speed_std: float = 0.05          # m/s
    claimed_std: float | None = None # m, accuracy the car reports; None = the truth


class RadioConfig(_Model):
    model: Literal["simple", "physical"] = "simple"
    range: float = 300.0             # m, hard cut-off in the simple model
    delay: float = 0.02              # s
    jitter: float = 0.0              # s, uniform extra delay in [0, jitter]
    loss: float = 0.0                # average packet loss probability
    burst_length: float = 1.0        # mean consecutive losses (1 = independent)
    # physical model
    tx_power_dbm: float = 20.0
    system_loss_db: float = 1.75
    sensitivity_dbm: float = -92.0
    carrier_ghz: float = 5.9
    los_exponent: float = 2.0
    los_nakagami_m: float = 1.05
    nlos_sigma_db: float = 4.1
    nlos_break_m: float = 180.0
    suburban: bool = False
    packet_bytes: int = 350          # on-air size incl. security, for channel load
    bitrate_mbps: float = 6.0
    background_vehicles: int = 0     # unseen transmitters sharing the channel
    hidden_fraction: float = 0.3     # share of channel load that carrier sensing misses


class BeaconConfig(_Model):
    policy: Literal["fixed", "etsi"] = "fixed"
    rate_hz: float = 10.0
    event_triggered: bool = False    # extra message immediately on hard braking
    compensate_delay: bool = True    # receiver extrapolates from the timestamp
    stale_after: float = 3.0         # s, discard older information


class VehicleConfig(_Model):
    length: float = 4.8
    width: float = 1.8
    max_accel: float = 2.0
    max_decel: float = 8.0
    comfort_decel: float = 2.5
    brake_dead_time: float = 0.1     # s
    brake_tau: float = 0.15          # s, first-order lag


class PolicyConfig(_Model):
    period: float = 0.1              # s between decisions
    horizon: float = 6.0             # s
    rollout_dt: float = 0.1
    warn_decel: float = 2.0          # warn when at least this braking is needed
    brake_decel: float = 3.0         # brake when at least this braking is needed
    priority_brake_decel: float = 4.5  # same, for the car with right of way
    emergency_decel: float = 5.0     # UN R152 minimum emergency braking demand
    release_hold: float = 0.4        # s
    margin_long: float = 1.0         # m, to a car ahead in our own lane
    margin_cross: float = 2.0        # m, ahead of and behind crossing traffic
    margin_lat: float = 0.3          # m
    sigma_gain: float = 1.0          # margin added per metre of position std
    sigma_cap: float = 4.0           # m
    creep_after: float = 3.0         # s of standoff before the car with right of way edges forward
    creep_speed: float = 2.0         # m/s
    idm_headway: float = 1.2         # s
    idm_gap: float = 2.0             # m
    cautious_speed: float | None = None  # slow to this speed at blind junctions
    response: Literal["auto", "warn"] = "auto"
    reaction_median: float = 1.25    # s, human reaction in "warn" mode
    reaction_log_sd: float = 0.25
    driver_decel: float = 6.0


Arm = Literal["none", "local", "v2v", "oracle"]


class ScenarioConfig(_Model):
    name: Literal["intersection", "braking", "traffic"] = "intersection"
    speed: float = 13.9              # m/s nominal
    speed_jitter: float = 0.1        # relative, uniform +/-
    # intersection
    setback: float = 3.0             # m from road edge to building
    buildings: bool = True
    offset_range: float = 3.0        # s, arrival offset uniform +/-
    other: Literal["mixed", "violator", "cooperative"] = "mixed"
    maneuvers: Literal["mixed", "straight"] = "mixed"
    lead_in: float = 8.0             # s of driving before the conflict point
    # braking
    platoon: int = 5
    headway: float = 1.0             # s, bumper to bumper
    lead_decel: float = 7.0          # m/s^2
    mild_fraction: float = 0.25      # runs in which the leader only slows gently
    decel_spread: float = 1.5        # m/s^2, per-car braking capability +/-
    # traffic
    flow: float = 300.0              # vehicles/h per entry road
    duration: float = 90.0           # s
    hazard_rate: float = 0.5         # sudden stops per vehicle-minute
    violation_prob: float = 0.05     # chance per junction of failing to yield


class Config(_Model):
    seed: int = 0
    arm: Arm = "v2v"
    dt: float = 0.05
    adoption: float = 1.0            # fraction of cars that have V2V
    scenario: ScenarioConfig = Field(default_factory=ScenarioConfig)
    vehicle: VehicleConfig = Field(default_factory=VehicleConfig)
    sensor: SensorConfig = Field(default_factory=SensorConfig)
    gnss: GnssConfig = Field(default_factory=GnssConfig)
    radio: RadioConfig = Field(default_factory=RadioConfig)
    beacon: BeaconConfig = Field(default_factory=BeaconConfig)
    policy: PolicyConfig = Field(default_factory=PolicyConfig)

    def with_(self, overrides: dict[str, Any]) -> "Config":
        """Copy with dotted-path overrides, e.g. ``{"radio.loss": 0.3}``."""
        data = self.model_dump()
        for path, value in overrides.items():
            node = data
            *parents, leaf = path.split(".")
            for key in parents:
                node = node[key]
            if leaf not in node:
                raise KeyError(f"unknown config key: {path}")
            node[leaf] = value
        return Config.model_validate(data)

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.model_dump(), sort_keys=True).encode()).hexdigest()[:16]

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
