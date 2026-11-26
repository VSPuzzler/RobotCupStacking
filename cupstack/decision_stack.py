"""Closed-loop primitive selection from the same fixed starts as scripted_stack."""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import numpy as np

from .decisions import DecisionError, DecisionsClient
from .primitives import PrimitiveResult, Primitives
from .scene import ARM_NAMES
from .scripted_stack import make_sim
from .task import TASKS, get_task, pyramid3


@dataclass
class Option:
    primitive: str
    kwargs: dict
    description: str

    def execute(self, primitives):
        if self.primitive not in Primitives.LIBRARY:
            raise ValueError(f"Unknown primitive: {self.primitive}")
        return getattr(primitives, self.primitive)(**self.kwargs)


class PrimitiveOptions:
    """Ground existing primitives in current poses, with deterministic arm assignment.

    Guards enforce basic pick/place ordering. The existing primitive IK still validates
    motion before execution; this is not a cup-aware collision feasibility filter.
    """
    def __init__(self, primitives, task=None):
        self.prim = primitives
        self.task = task or pyramid3()
        self.index = 0
        self.holding = False
        self.released = False
        self.retreated = False

    @property
    def done(self):
        return self.index == len(self.task.plan)

    def _cup(self, cup):
        spec = self.task.cups[cup]
        return spec.grasp_dz, spec.height / 2 + spec.grasp_dz   # (grasp offset, grasp height on the table)

    def observe(self, history):
        sim, task = self.prim.sim, self.task
        cup = task.plan[self.index][1]
        return {
            "sim_time_s": sim.time,
            "cups": {c: {"xyz": sim.cup_pose(c).translation().tolist(),
                          "rotation": sim.cup_pose(c).rotation().matrix().tolist()}
                     for c in task.starts},
            "arms": {a: {"q": sim.q(a).tolist(),
                          "ee_xyz": self.prim.ee(a).translation().tolist(),
                          "finger_width_m": sim.finger_width(a)} for a in ARM_NAMES},
            "targets": {c: list(p) for c, p in task.targets.items()},
            "active_arm": task.plan[self.index][0], "active_cup": cup,
            "holding": self.holding, "released": self.released,
            "retreated": self.retreated, "placement_tolerance_m": task.tol,
            "safe_hand_z_m": task.z_safe, "grasp_offset_z_m": self._cup(cup)[0],
            "history": history,
        }

    def options(self, obs):
        arm, cup = obs["active_arm"], obs["active_cup"]
        ee = np.array(obs["arms"][arm]["ee_xyz"])
        pos = np.array(obs["cups"][cup]["xyz"])
        target = np.array(self.task.target(cup))
        grasp_dz, z_grasp = self._cup(cup)
        z_safe = self.task.z_safe
        options = {}

        def add(key, primitive, description, **kwargs):
            options[key] = Option(primitive, kwargs, description)

        add("reobserve", "reobserve", "Wait 0.1 s if the scene needs settling; current exact poses are already supplied.")
        if self.released:
            if not self.retreated:
                add("retreat", "retreat", "Raise hand 15 cm clear of the released cup.", arm=arm, dz=0.15)
            else:
                add("park", "park", "Park the active arm, then proceed to the next cup.", arm=arm)
            return options

        xy = target[:2] if self.holding else pos[:2]
        aligned = np.linalg.norm(ee[:2] - xy) < 0.008
        if not self.holding:
            grasp_z = pos[2] + grasp_dz
            at_pregrasp = aligned and abs(ee[2] - z_safe) < 0.006
            at_grasp = aligned and abs(ee[2] - grasp_z) < 0.006
            if not (at_pregrasp or at_grasp):
                add("approach", "approach", "Move above the observed active cup at safe transit height.",
                    arm=arm, xy=xy.tolist(), z=z_safe)
            if aligned and ee[2] > grasp_z + 0.002:
                # Keep the proven fixed descent from the safe pre-grasp pose;
                # IK tracking tolerances should not retune the baseline motion.
                dz = z_safe - z_grasp if abs(ee[2] - z_safe) < 0.006 else ee[2] - grasp_z
                add("lower", "lower", f"Lower hand by {dz:.4f} m to grasp height z={grasp_z:.4f} m above the active cup.",
                    arm=arm, dz=float(dz))
            if at_grasp:
                add("grasp", "grasp", "Close fingers on the active cup; check finger width.", arm=arm, cup=cup)
        else:
            # Same carry and release heights as the proven scripted baseline.
            carry_z = target[2] + grasp_dz + 0.12
            release_z = target[2] + grasp_dz + 0.004
            if pos[2] < self.task.cups[cup].height / 2 + 0.095 and not aligned:   # not yet lifted (0.14 m for the standard cup)
                add("lift", "lift", "Lift the grasped cup 12 cm before transport.", arm=arm, dz=0.12)
            elif not (aligned and (abs(ee[2] - carry_z) < 0.006 or abs(ee[2] - release_z) < 0.006)):
                add("transport", "transport", "Carry the cup above its target, then descend to pre-place height.",
                    arm=arm, xy=xy.tolist(), z=float(carry_z))
            if aligned and ee[2] > release_z + 0.002:
                dz = 0.12 - 0.004 if abs(ee[2] - carry_z) < 0.006 else ee[2] - release_z
                add("lower", "lower", f"Lower hand by {dz:.4f} m to release height z={release_z:.4f} m at the target.",
                    arm=arm, dz=float(dz))
            if aligned and abs(ee[2] - release_z) < 0.006:
                add("release", "release", "Open fingers to place the cup at its target.", arm=arm)

        # Fine alignment options are grounded each time, available near contact only.
        if abs(ee[2] - (target[2] if self.holding else pos[2]) - grasp_dz) < 0.04:
            for axis, delta in (("x", xy[0] - ee[0]), ("y", xy[1] - ee[1])):
                if abs(delta) > 0.002:
                    step = float(np.clip(delta, -0.005, 0.005))
                    add(f"align_{axis}", "move_delta", f"Nudge {axis} by {step:+.4f} m toward alignment.",
                        arm=arm, **{f"d{axis}": step})
        return options

    def update(self, option, result):
        if not result.ok:
            return
        if option.primitive == "grasp":
            self.holding = True
        elif option.primitive == "release":
            self.holding, self.released = False, True
        elif option.primitive == "retreat":
            self.retreated = True
        elif option.primitive == "park" and self.released and self.retreated:
            self.index += 1
            self.released = self.retreated = False


def _task_kwargs(client, task):
    """The original three-cup prompt stays byte-identical; other tasks get their own goal."""
    if task.name == "pyramid3" or not getattr(client, "accepts_task_text", False):
        return {}
    return {"task_text": fixed_plan_prompt(task)}


def fixed_plan_prompt(task):
    return (f"Goal: {task.description} Use the offered motion primitives. World coordinates are "
            "metres, z up. Arm assignment and cup order are fixed; the observation names the "
            "active arm and cup and their targets. For EACH active cup, approach above it, lower "
            "to grasp height, grasp, lift, transport above its target, lower to release height, "
            "release, retreat, and park. History entries for other cups do not complete steps "
            "for the current cup. Rise before horizontal travel; align before lowering; release "
            "only at the target. Reobserve if state is uncertain. Minimize unnecessary actions. "
            "Primitive ok reports execution status, not guaranteed physical task success.")


def evaluate(sim, task=None):
    """Check placement throughout the settling window (three seconds by default)."""
    task = task or pyramid3()
    cups = {}
    success = True
    for _ in range(30):
        sim.hold(task.settle / 30)
        for cup, target in task.targets.items():
            p = sim.cup_pose(cup).translation()
            err = float(np.linalg.norm(p - np.array(target)))
            previous = cups.get(cup, {}).get("max_settle_error_m", 0.0)
            cups[cup] = {"pos": p.tolist(), "error_m": err,
                         "max_settle_error_m": max(previous, err)}
            success &= err < task.tol
    return {"success": bool(success), "cups": cups}


def run(client, meshcat=None, max_decisions=100, verbose=True, task=None):
    if max_decisions <= 0:
        raise ValueError("max_decisions must be positive")
    task = task or pyramid3()
    wall0 = time.perf_counter()
    sim, prim = make_sim(task, meshcat)
    policy = PrimitiveOptions(prim, task)
    sim.hold(1.0)
    log, error = [], None
    for _ in range(max_decisions):
        if policy.done:
            break
        # History contains outcomes, not recursively nested observations.
        history = [{k: row[k] for k in ("arm", "cup", "choice", "primitive", "result")} for row in log]
        obs = policy.observe(history)
        options = policy.options(obs)
        descriptions = {key: option.description for key, option in options.items()}
        row = {"arm": obs["active_arm"], "cup": obs["active_cup"],
               "observation": obs, "options": {k: asdict(v) for k, v in options.items()}}
        decision_start = time.perf_counter()
        try:
            decision = client.next_action(obs, descriptions, **_task_kwargs(client, task))
            if decision.choice not in options:
                raise DecisionError("Selected action is outside the offered options")
        except DecisionError as exc:
            error = str(exc)
            row["error"] = error
            log.append(row)
            break
        option = options[decision.choice]
        row.update(asdict(decision))
        row.update(primitive=option.primitive, kwargs=option.kwargs,
                   decision_to_action_s=time.perf_counter() - decision_start)
        execution_start = sim.time
        try:
            result = option.execute(prim)
        except RuntimeError as exc:
            result = PrimitiveResult(option.primitive, False, sim.time - execution_start,
                                     str(exc))
        row["result"] = asdict(result)
        log.append(row)
        policy.update(option, result)
        if verbose:
            print(f"[{sim.time:6.1f}s] {obs['active_arm']} {obs['active_cup']} "
                  f"{decision.choice}: ok={result.ok} p_choice={decision.p_choice:.3f} "
                  f"api_confidence={decision.api_confidence:.3f}", flush=True)
        if not result.ok:
            error = f"Primitive failed: {result.name}: {result.info}"
            break
    if not policy.done and error is None:
        error = "Decision budget exhausted"
    out = evaluate(sim, task)
    out.update(task=task.name, policy="fixed_plan",
               success=out["success"] and policy.done and error is None,
               error=error, sim_time_s=sim.time, wall_time_s=time.perf_counter() - wall0,
               start={c: list(xy) for c, xy in task.starts.items()},
               decision_count=len(log), decision_log=log,
               primitive_log=[asdict(r) for r in prim.log])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", default="pyramid3", choices=sorted(TASKS))
    ap.add_argument("--json", default=None, help="default: results/decision_stack[_<task>].json")
    ap.add_argument("--html", help="write a self-contained Meshcat replay")
    ap.add_argument("--max-decisions", type=int, default=100)
    ap.add_argument("--timeout", type=float, default=30.0)
    args = ap.parse_args()
    try:
        client = DecisionsClient(timeout=args.timeout)
    except (DecisionError, ValueError) as exc:
        ap.error(str(exc))
    if args.max_decisions <= 0:
        ap.error("--max-decisions must be positive")
    meshcat = None
    if args.html:
        from pydrake.all import StartMeshcat
        meshcat = StartMeshcat()
        meshcat.StartRecording(set_visualizations_while_recording=False)
    task = get_task(args.task)
    out = run(client, meshcat, args.max_decisions, task=task)
    suffix = "" if task.name == "pyramid3" else f"_{task.name}"
    path = Path(args.json or f"results/decision_stack{suffix}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    if meshcat is not None:
        meshcat.StopRecording()
        meshcat.PublishRecording()
        html = Path(args.html)
        html.parent.mkdir(parents=True, exist_ok=True)
        html.write_text(meshcat.StaticHtml())
    print(json.dumps({k: v for k, v in out.items() if k not in ("decision_log", "primitive_log")}, indent=2))
    return 0 if out["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
