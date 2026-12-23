"""Command line: ``v2v menu``, ``v2v demo``, ``v2v compare``, ``v2v experiment``."""

from __future__ import annotations

from pathlib import Path

import typer
import yaml

from v2v.config import Config

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Decentralised V2V collision avoidance in SUMO.")

# Chosen so that the difference between arms is easy to see; not representative (see the experiments for rates).
DEMOS = {
    "intersection": {"seed": 1, "scenario.speed": 17.0, "scenario.setback": 1.0, "scenario.other": "violator",
                     "scenario.maneuvers": "straight", "scenario.offset_range": 0.5},
    "braking": {"seed": 3, "scenario.speed": 25.0, "scenario.headway": 0.3, "scenario.mild_fraction": 0.0},
    "traffic": {"seed": 8, "scenario.duration": 60.0, "scenario.flow": 300.0},
}
ARMS = ("none", "local", "v2v", "oracle")


def demo_config(scenario: str, arm: str, seed: int | None = None, settings: list[str] | None = None) -> Config:
    from v2v.experiments import calibrated
    if scenario not in DEMOS:
        raise typer.BadParameter(f"scenario must be one of {', '.join(DEMOS)}")
    if arm not in ARMS:
        raise typer.BadParameter(f"arm must be one of {', '.join(ARMS)}")
    over = {"scenario.name": scenario, "arm": arm} | calibrated(arm) | DEMOS[scenario]
    if seed is not None:
        over["seed"] = seed
    for s in settings or []:
        key, _, value = s.partition("=")
        over[key] = yaml.safe_load(value)
    try:
        return Config().with_(over)
    except (KeyError, ValueError) as e:
        raise typer.BadParameter(str(e)) from None


def report(res) -> None:
    hits = res.truth.collisions
    typer.echo(f"\nResult: {len(hits)} collision(s)" + (f", first at {hits[0].t:.2f} s, {hits[0].impact_speed:.1f} m/s" if hits else "")
               + f"; closest approach {min(res.truth.min_distance.values(), default=float('nan')):.2f} m"
               + (f"; {100 * res.delivery_ratio:.0f}% of packets delivered" if res.packets else ""))


@app.command()
def demo(scenario: str = typer.Argument(help="intersection, braking or traffic"),
         arm: str = typer.Option("v2v", help="none, local, v2v or oracle"),
         seed: int = typer.Option(None, help="traffic seed; same seed = same situation in every arm"),
         delay: int = typer.Option(75, help="ms per simulation step shown on screen; higher is slower"),
         log: bool = typer.Option(True, help="print what each car decides and why"),
         packets: bool = typer.Option(False, help="also print every packet"),
         gui: bool = typer.Option(True, help="open sumo-gui (off: text only)"),
         set_: list[str] = typer.Option(None, "--set", help="any setting, e.g. --set radio.loss=0.5"),
         screenshot: list[str] = typer.Option(None, help="TIME:FILE.png", hidden=True)):
    """Watch the cars live in the SUMO window."""
    from v2v.sim.runner import simulate
    from v2v.viz.gui_overlay import Overlay
    cfg = demo_config(scenario, arm, seed, set_)
    shots = {float(s.split(":", 1)[0]): s.split(":", 1)[1] for s in screenshot or []}
    overlay = Overlay(log=log, packets=packets, screenshots=shots, delay_ms=delay)
    typer.echo(f"{scenario}, arm {arm}, seed {cfg.seed}. " + (
        "Car colours: white cruising, yellow warning, orange braking, red emergency, purple crashed. "
        "Blue lines are delivered packets, red lines lost ones.\n" if gui else "\n"))
    report(simulate(cfg, gui=True, observer=overlay, delay_ms=delay) if gui
           else simulate(cfg, observer=lambda run, t, f: [overlay._report(t, c) for c in f]))


@app.command()
def compare(scenario: str = typer.Argument(help="intersection, braking or traffic"),
            seed: int = typer.Option(None), out: Path = typer.Option(None),
            arms: str = typer.Option("local,v2v", help="comma-separated"),
            set_: list[str] = typer.Option(None, "--set"),
            still: list[float] = typer.Option(None, help="write PNG frames at these times instead of a video")):
    """Render the same situation under different arms, side by side, to MP4."""
    from v2v.viz.render import compare as render
    names = arms.split(",")
    cfgs = {a: demo_config(scenario, a, seed, set_) for a in names}
    out = out or Path("results/videos") / f"{scenario}_seed{cfgs[names[0]].seed}.mp4"
    for a, r in zip(names, render(cfgs, names, out, stills=still or None)):
        typer.echo(f"{a}:"); report(r)
    typer.echo(f"wrote {out}" if not still else f"wrote stills next to {out}")


@app.command()
def experiment(name: str = typer.Argument(help="E1 to E11, or all"),
               tier: str = typer.Option("smoke", help="smoke (check), quick (rough) or full (reported)"),
               workers: int = typer.Option(None, help="default: as many as cores and memory allow")):
    """Run one experiment and store its data under results/<tier>/."""
    from v2v.experiments import TIERS, available, run_experiment
    if tier not in TIERS or (name != "all" and name not in available()):
        raise typer.BadParameter(f"choose from {', '.join(available())} and tiers {', '.join(TIERS)}")
    for e in available() if name == "all" else [name]:
        run_experiment(e, tier, workers)


@app.command()
def menu():
    """Choose a demo in a small window instead of typing options."""
    from v2v.viz.launcher import main
    main()


if __name__ == "__main__":
    app()
