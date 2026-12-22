"""Self-check: does this SUMO install behave the way the project relies on?

1. netconvert and sumo-gui ship with the wheel.
2. setSpeed + speedMode 96 fully overrides yielding, car-following and brake limits.
3. SUMO registers the resulting junction collision.
4. libsumo can be reloaded repeatedly, and traci gives identical trajectories.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import libsumo
import sumo
import traci

BIN = Path(sumo.SUMO_HOME) / "bin"
EXE = ".exe" if sys.platform == "win32" else ""


def build(d: Path) -> Path:
    (d / "n.nod.xml").write_text("""<nodes>
<node id="c" x="0" y="0" type="priority"/><node id="w" x="-200" y="0"/><node id="e" x="200" y="0"/>
<node id="s" x="0" y="-200"/><node id="n" x="0" y="200"/></nodes>""")
    e = "".join(f'<edge id="{a}{b}" from="{a}" to="{b}" numLanes="1" speed="30" priority="{p}"/>'
                for a, b, p in [("w", "c", 2), ("c", "e", 2), ("s", "c", 1), ("c", "n", 1)])
    (d / "n.edg.xml").write_text(f"<edges>{e}</edges>")
    net = d / "n.net.xml"
    subprocess.run([str(BIN / f"netconvert{EXE}"), "-n", str(d / "n.nod.xml"), "-e", str(d / "n.edg.xml"),
                    "-o", str(net)], check=True, capture_output=True)
    (d / "r.rou.xml").write_text("""<routes><vType id="car" length="4.8" width="1.8" minGap="0"
      accel="3" decel="8" emergencyDecel="9" sigma="0" speedDev="0"/>
      <route id="we" edges="wc ce"/><route id="sn" edges="sc cn"/></routes>""")
    return net


def drive(api, d: Path, net: Path, brake: bool, first: bool):
    args = ["-n", str(net), "-r", str(d / "r.rou.xml"), "--step-length", "0.05", "--step-method.ballistic",
            "--collision.check-junctions", "--collision.action", "warn", "--collision.mingap-factor", "0",
            "--time-to-teleport", "-1", "--no-step-log", "--no-warnings"]
    if first:
        api.start([str(BIN / f"sumo{EXE}"), *args])
    else:
        api.load(args)
    for v, r in (("a", "we"), ("b", "sn")):
        api.vehicle.add(v, r, typeID="car", departPos="60", departSpeed="15")
        api.vehicle.setSpeedMode(v, 96)
        api.vehicle.setLaneChangeMode(v, 0)
    speeds, xs, hits = [], [], 0
    v = 15.0
    for k in range(260):
        if brake and k > 40:
            v = max(0.0, v - 12.0 * 0.05)         # beyond decel and emergencyDecel
        api.vehicle.setSpeed("a", v)
        api.vehicle.setSpeed("b", 15.0)
        api.simulationStep()
        speeds.append((v, api.vehicle.getSpeed("a"), api.vehicle.getSpeed("b")))
        xs.append(api.vehicle.getPosition("a"))
        hits += len(api.simulation.getCollisions())
    return speeds, xs, hits


def main() -> int:
    ok = True

    def check(name, good, detail=""):
        nonlocal ok
        ok &= bool(good)
        print(f"[{'ok' if good else 'FAIL'}] {name} {detail}")

    for tool in ("sumo", "sumo-gui", "netconvert"):
        check(f"{tool} present", (BIN / f"{tool}{EXE}").exists())
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        net = build(d)
        free = drive(libsumo, d, net, brake=False, first=True)
        dev = max(max(abs(a - c), abs(b - 15)) for c, a, b in free[0])
        check("speeds obey our commands through the junction", dev < 1e-6, f"max deviation {dev:.2e} m/s")
        check("junction collision registered", free[2] > 0, f"{free[2]} collision records")
        hard = drive(libsumo, d, net, brake=True, first=False)
        dev = max(abs(a - c) for c, a, _ in hard[0])
        check("braking is not clipped by SUMO", dev < 1e-6, f"max deviation {dev:.2e} m/s")
        again = [drive(libsumo, d, net, brake=False, first=False) for _ in range(20)]
        check("20 reloads give identical runs", all(r == free for r in again))
        libsumo.close()
        sock = drive(traci, d, net, brake=False, first=True)
        traci.close()
        err = max(abs(p[0] - q[0]) + abs(p[1] - q[1]) for p, q in zip(sock[1], free[1]))
        check("traci matches libsumo", err < 1e-9, f"max position difference {err:.2e} m")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
