# V2V collision avoidance

Cars in a SUMO simulation broadcast their position, speed, heading and braking to each other, predict collisions, and
warn or brake. There is no central controller. The project measures **when this beats cars that rely only on their own
sensors, and how radio delay, loss, rate, position error and adoption limit the benefit**.

Course project for CS-335 Internet of Things; the proposal is in [references/proposal.pdf](references/proposal.pdf).

## Set up

Needs Python 3.11 to 3.13. SUMO itself is installed from PyPI into the virtual environment.

```
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1     # Windows
bash scripts/setup.sh                                          # Linux, macOS
```

Then activate the environment (`.venv\Scripts\activate` or `source .venv/bin/activate`). Videos also need `ffmpeg`, and
the documents need `pdflatex`.

## Watch it work

```
v2v demo intersection                # blind junction, cars talk: hears the hidden car and stops
v2v demo intersection --arm local    # same seed, no radio: crash
v2v demo braking                     # line of cars, leader brakes hard
v2v demo traffic                     # 3x3 grid of junctions
v2v demo intersection --set radio.loss=0.9 --set radio.delay=0.5 --packets
v2v compare intersection             # side-by-side video in results/videos/
```

Blue lines are delivered packets, red lines are lost ones (in the grid, only between cars close to each other). Cars are white (cruising), yellow (warning), orange
(braking), red (emergency braking) or purple (crashed). The terminal explains each decision. The demo seeds were
picked to show the difference clearly; the experiments give the actual rates.

## Reproduce the results

```
python scripts/reproduce_all.py --tier smoke    # checks the whole chain
python scripts/reproduce_all.py --tier full     # the reported results; resumes if interrupted
v2v experiment E3 --tier full                   # a single experiment
python scripts/analyse.py --tier full           # figures and tables only
```

Each experiment is one file in [experiments/](experiments/), with its question and the hypothesis written before the
final run. Output goes to `results/<tier>/`: raw data (`.parquet`), tables (`.csv`), `numbers.json` and `figures/`.

| | Question |
|---|---|
| E0 | Is the simulator trustworthy? |
| E1 | Does V2V reduce collisions compared with local sensing? |
| E2 | At which speeds, visibility, headways and densities does it matter? |
| E3, E4, E5 | How much delay, packet loss, and how low a broadcast rate can be tolerated? |
| E6 | When is information too stale to help? |
| E7 | What does it cost in false warnings and unnecessary braking? |
| E8 | How does the benefit grow with adoption? |
| E9 | At what position error does it stop helping? |
| E10 | Does it survive a realistic, congested radio channel? |
| E11 | What if the car only warns a human driver? |

## Tests

```
python -m pytest                 # everything
python -m pytest -m "not slow"   # without the behavioural gates
python -m pytest -n 3            # in parallel, memory permitting
```

## Where things are

[docs/architecture.md](docs/architecture.md) explains the design, [docs/parameters.md](docs/parameters.md) gives the
source of every number, [report/main.pdf](report/main.pdf) is the full report and [slides/main.pdf](slides/main.pdf)
the presentation.
