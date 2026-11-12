"""Scripted three-cup pyramid with two iiwa arms (Progress Update 1 deliverable).

    python -m cupstack.scripted_stack [--html out.html] [--meshcat]
"""
import argparse
import json
import time

import numpy as np

from .executor import DualArmSim
from .primitives import Primitives
from .scene import CUP_HEIGHT

PYR_X = 0.35
BASE_DY = 0.05            # base cups at y = -/+ BASE_DY (centres 0.10 m apart)
TARGETS = {               # cup -> (x, y, z of cup centre)
    "cup_left":  (PYR_X, -BASE_DY, CUP_HEIGHT / 2),
    "cup_right": (PYR_X, +BASE_DY, CUP_HEIGHT / 2),
    "cup_top":   (PYR_X, 0.0, CUP_HEIGHT * 1.5),
}
START = {"cup_left": (0.35, -0.30), "cup_right": (0.35, 0.30), "cup_top": (0.50, -0.25)}
PLAN = [("left", "cup_left"), ("right", "cup_right"), ("left", "cup_top")]
TOL = 0.02                # placement tolerance (m)
SETTLE = 3.0              # must stay put this long after final release (s)


def run(meshcat=None, verbose=True, seed=0, noise=0.0, layout="pyramid3"):
    """Open-loop scripted pyramid. With noise=True the pick positions come from a single noisy
    reading taken from the home pose (same noise model as the closed-loop runs); no feedback."""
    from .perception import PerceptionNoise
    from .layouts import get_layout
    from .scene import Q_HOME
    L = get_layout(layout)
    starts = L.starts(seed)
    plan, targets_ = L.plan, L.targets
    sim = DualArmSim(starts, meshcat)
    prim = Primitives(sim)
    pn = PerceptionNoise(k=0.02 if noise is True else float(noise), seed=1000 + seed) if noise else None
    sim.hold(1.0)
    wall0 = time.time()
    for arm, cup in plan:
        tx, ty, tz = targets_[cup]
        cup_xy = None
        if pn is not None:
            hand = prim.ik.fk(arm, Q_HOME[arm]).translation()
            cup_xy = pn.read(sim.cup_pose(cup).translation(), hand)[:2]
        r = prim.pick_and_place(arm, cup, (tx, ty), tz, cup_xy)
        if verbose:
            print(f"[{sim.time:6.1f}s] {arm:5s} {cup:9s} -> {'ok' if r.ok else 'FAILED: ' + r.name + ' ' + r.info}")
        if not r.ok:
            break
    sim.hold(SETTLE)
    out = {"client": "scripted_open_loop", "condition": "open_loop", "seed": seed, "noise": float(noise), "layout": layout,
           "starts": starts, "sim_time_s": sim.time, "wall_time_s": time.time() - wall0, "cups": {}}
    ok = True
    for cup, (tx, ty, tz) in targets_.items():
        p = sim.cup_pose(cup).translation()
        err = float(np.linalg.norm(p - np.array([tx, ty, tz])))
        out["cups"][cup] = {"pos": p.round(4).tolist(), "error_m": round(err, 4)}
        ok &= err < TOL
    out["success"] = bool(ok)
    out["collapsed"] = bool(any(v["error_m"] > 0.05 for v in out["cups"].values()))
    out["n_decisions"] = 0
    out["primitive_log"] = [r.__dict__ for r in prim.log]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--html", help="write a Meshcat recording (self-contained HTML)")
    ap.add_argument("--json", help="write result summary JSON")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--layout", default="pyramid3")
    args = ap.parse_args()
    meshcat = None
    if args.html:
        from pydrake.all import StartMeshcat
        meshcat = StartMeshcat()
        meshcat.StartRecording(set_visualizations_while_recording=False)
    out = run(meshcat, seed=args.seed, noise=args.noise, layout=args.layout)
    if meshcat is not None:
        meshcat.StopRecording(); meshcat.PublishRecording()
        open(args.html, "w").write(meshcat.StaticHtml())
    print(json.dumps({k: v for k, v in out.items() if k != "primitive_log"}, indent=2))
    if args.json:
        json.dump(out, open(args.json, "w"), indent=2)
    return 0 if out["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
