"""Scripted three-cup pyramid with two iiwa arms (Progress Update 1 deliverable).

    python -m cupstack.scripted_stack [--html out.html] [--meshcat]
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from .executor import DualArmSim
from .primitives import Primitives
from .task import TASKS, get_task, pyramid3

# Original three-cup experiment (kept as module constants for existing callers).
_DEFAULT = pyramid3()
TARGETS = _DEFAULT.targets   # cup -> (x, y, z of cup centre)
START = _DEFAULT.starts
PLAN = _DEFAULT.plan


def make_sim(task, meshcat=None):
    sim = DualArmSim(task.starts, meshcat, task.cups, task.gripper)
    return sim, Primitives(sim, task.z_safe, task.carry_v_scale)


def run(meshcat=None, verbose=True, task=None):
    task = task or _DEFAULT
    sim, prim = make_sim(task, meshcat)
    sim.hold(1.0)
    wall0 = time.time()
    for arm, cup in task.plan:
        tx, ty, tz = task.target(cup)
        r = prim.pick_and_place(arm, cup, (tx, ty), tz)
        if verbose:
            print(f"[{sim.time:6.1f}s] {arm:5s} {cup:9s} -> {'ok' if r.ok else 'FAILED: ' + r.name + ' ' + r.info}")
        if not r.ok:
            break
    sim.hold(task.settle)
    out = {"task": task.name, "sim_time_s": sim.time, "wall_time_s": time.time() - wall0, "cups": {}}
    ok = True
    for cup, (tx, ty, tz) in task.targets.items():
        p = sim.cup_pose(cup).translation()
        err = float(np.linalg.norm(p - np.array([tx, ty, tz])))
        out["cups"][cup] = {"pos": p.round(4).tolist(), "error_m": round(err, 4)}
        ok &= err < task.tol
    out["success"] = bool(ok)
    out["primitive_log"] = [r.__dict__ for r in prim.log]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="pyramid3", choices=sorted(TASKS))
    ap.add_argument("--html", help="write a Meshcat recording (self-contained HTML)")
    ap.add_argument("--json", help="write result summary JSON")
    args = ap.parse_args()
    meshcat = None
    if args.html:
        from pydrake.all import StartMeshcat
        meshcat = StartMeshcat()
        meshcat.StartRecording(set_visualizations_while_recording=False)
    out = run(meshcat, task=get_task(args.task))
    if meshcat is not None:
        meshcat.StopRecording()
        meshcat.PublishRecording()
        Path(args.html).write_text(meshcat.StaticHtml())
    print(json.dumps({k: v for k, v in out.items() if k != "primitive_log"}, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2))
    return 0 if out["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
