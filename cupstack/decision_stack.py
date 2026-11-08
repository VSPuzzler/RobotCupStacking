"""Closed-loop primitive selection from the same fixed starts as scripted_stack."""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import numpy as np

from .decisions import DecisionError, DecisionsClient
from .executor import DualArmSim
from .primitives import GRASP_DZ, PrimitiveResult, Primitives, Z_GRASP, Z_SAFE
from .scene import ARM_NAMES
from .scripted_stack import PLAN, SETTLE, START, TARGETS, TOL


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
    def __init__(self, primitives):
        self.prim = primitives
        self.index = 0
        self.holding = False
        self.released = False
        self.retreated = False

    @property
    def done(self):
        return self.index == len(PLAN)

    def observe(self, history):
        sim = self.prim.sim
        return {
            "sim_time_s": sim.time,
            "cups": {c: {"xyz": sim.cup_pose(c).translation().tolist(),
                          "rotation": sim.cup_pose(c).rotation().matrix().tolist()}
                     for c in START},
            "arms": {a: {"q": sim.q(a).tolist(),
                          "ee_xyz": self.prim.ee(a).translation().tolist(),
                          "finger_width_m": sim.finger_width(a)} for a in ARM_NAMES},
            "targets": {c: list(p) for c, p in TARGETS.items()},
            "active_arm": PLAN[self.index][0], "active_cup": PLAN[self.index][1],
            "holding": self.holding, "released": self.released,
            "retreated": self.retreated, "placement_tolerance_m": TOL,
            "safe_hand_z_m": Z_SAFE, "grasp_offset_z_m": GRASP_DZ,
            "history": history,
        }

    def options(self, obs):
        arm, cup = obs["active_arm"], obs["active_cup"]
        ee = np.array(obs["arms"][arm]["ee_xyz"])
        pos = np.array(obs["cups"][cup]["xyz"])
        target = np.array(TARGETS[cup])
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
            grasp_z = pos[2] + GRASP_DZ
            at_pregrasp = aligned and abs(ee[2] - Z_SAFE) < 0.006
            at_grasp = aligned and abs(ee[2] - grasp_z) < 0.006
            if not (at_pregrasp or at_grasp):
                add("approach", "approach", "Move above the observed active cup at safe transit height.",
                    arm=arm, xy=xy.tolist(), z=Z_SAFE)
            if aligned and ee[2] > grasp_z + 0.002:
                # Keep the proven fixed descent from the safe pre-grasp pose;
                # IK tracking tolerances should not retune the baseline motion.
                dz = Z_SAFE - Z_GRASP if abs(ee[2] - Z_SAFE) < 0.006 else ee[2] - grasp_z
                add("lower", "lower", f"Lower hand by {dz:.4f} m to grasp height z={grasp_z:.4f} m above the active cup.",
                    arm=arm, dz=float(dz))
            if at_grasp:
                add("grasp", "grasp", "Close fingers on the active cup; check finger width.", arm=arm, cup=cup)
        else:
            # Same carry and release heights as the proven scripted baseline.
            carry_z = target[2] + GRASP_DZ + 0.12
            release_z = target[2] + GRASP_DZ + 0.004
            if pos[2] < 0.14 and not aligned:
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
        if abs(ee[2] - (target[2] if self.holding else pos[2]) - GRASP_DZ) < 0.04:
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


def evaluate(sim):
    """Check placement throughout the three-second settling window."""
    cups = {}
    success = True
    for _ in range(30):
        sim.hold(SETTLE / 30)
        for cup, target in TARGETS.items():
            p = sim.cup_pose(cup).translation()
            err = float(np.linalg.norm(p - np.array(target)))
            previous = cups.get(cup, {}).get("max_settle_error_m", 0.0)
            cups[cup] = {"pos": p.tolist(), "error_m": err,
                         "max_settle_error_m": max(previous, err)}
            success &= err < TOL
    return {"success": bool(success), "cups": cups}


def run(client, meshcat=None, max_decisions=100, verbose=True):
    if max_decisions <= 0:
        raise ValueError("max_decisions must be positive")
    wall0 = time.perf_counter()
    sim = DualArmSim(START, meshcat)
    prim = Primitives(sim)
    policy = PrimitiveOptions(prim)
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
            decision = client.next_action(obs, descriptions)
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
    out = evaluate(sim)
    out.update(success=out["success"] and policy.done and error is None,
               error=error, sim_time_s=sim.time, wall_time_s=time.perf_counter() - wall0,
               start={c: list(xy) for c, xy in START.items()},
               decision_count=len(log), decision_log=log,
               primitive_log=[asdict(r) for r in prim.log])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", default="results/decision_stack.json")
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
    out = run(client, meshcat, args.max_decisions)
    path = Path(args.json)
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
