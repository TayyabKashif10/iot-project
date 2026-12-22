# Architecture

```
              +------------------------- one car -------------------------+
 own sensor ->| Tracker  ->  Predictor  ->  Policy  ->  acceleration ask  |-> Actuator -> SUMO
 radio bytes->| (fusion)     (roll-outs)    (states)                      |
              |                                  \-> Message (40 bytes) --|-> Channel -> other cars
              +-----------------------------------------------------------+
```

| Step | Code | What it does |
|---|---|---|
| Sense | `env/sensor.py`, `env/gnss.py` | Detections within range that no building or car hides; noisy own position |
| Exchange | `agent/messages.py`, `env/channel.py` | Encode, broadcast, lose or delay, decode |
| Track | `agent/tracker.py` | Filter detections, extrapolate messages to now, merge both views of the same car |
| Predict | `agent/predictor.py` | Roll us and them forward 6 s; time to contact, closest approach, gentlest sufficient braking |
| Act | `agent/policy.py`, `agent/driver.py` | Right of way, thresholds, hysteresis; or warn a simulated human |

**No central controller.** `Agent.step` is the only way in or out of a car. It takes instrument readings, detections
and received bytes, and returns an acceleration request and bytes to send. `tests/test_isolation.py` fails if agent
code imports anything from the simulation.

**SUMO's role.** SUMO moves cars along their routes at exactly the speed we command (`speedMode 96`). Its own
collision avoidance, yielding and insertion checks are off: they use perfect knowledge and would hide the effect under study.

**Order of events in one time step.** SUMO moves the cars; ground truth checks for collisions; due packets arrive;
each car senses, decides (10 Hz) and broadcasts; new speeds take effect in the next step. A packet therefore needs at
least one step (50 ms; 100 ms in the traffic grid) to have an effect.

**Standoffs.** Two stopped cars can each wait for the other. After 3 s the one with right of way creeps past at up to 2 m/s
if its path is free, then the other tries. Cars cannot reverse, so a few nose-to-nose stops stay stuck; `timed_out` marks them.

**Randomness.** Every random number is a hash of (seed, purpose, who, when). Runs that share a seed share traffic,
sensor noise and packet fate, whatever else differs, which is what makes paired comparisons valid.

**Metrics.** `metrics/summary.py`. A run's *counterfactual* is the same seed with avoidance off. It tells us whether a
crash was coming (`hazard`), when, and whether the cars would have passed at least 3 m apart anyway (`safe`), in which
case any braking was unnecessary. A warning counts as false if the same predictor, given perfect information at that
moment, sees no conflict.
