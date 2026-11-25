"""Hierarchical policy: skill library (hand-written or LLM-authored) + Decisions API selection.

Unlike `decision_stack` (fixed cup order, fixed arm assignment, fine-grained motion
choices), the low-level policy here chooses *which* cup, *which* arm and *which* slot at
every step, from feasibility-filtered skill instances plus always-available general
primitives. The same code runs any `TaskSpec`.

    python -m cupstack.skill_stack --task pyramid6 --skills generated
    python -m cupstack.skill_stack --task pyramid6 --skills results/skills/generated_pyramid3.json
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

from .decisions import Decision, DecisionError, DecisionsClient
from .primitives import PrimitiveResult
from .scripted_stack import make_sim
from .skills import HANDWRITTEN, World, execute, ground, validate_library
from .task import TASKS, get_task


def policy_prompt(task, library):
    skills = "; ".join(f"{s['name']}: {s['description']}" for s in library["skills"])
    return (f"Goal: {task.description} Every slot must end up holding a cup of its size class; "
            "a slot can only be filled after the slots supporting it. World coordinates are "
            "metres, z up. You control two arms (left, right). Each offered option is either a "
            "skill instance (a parameterised multi-step routine, bound to the arm/cup/slot shown "
            "in its key) or a general primitive. Options are already filtered for feasibility; "
            "only one arm may work in the shared workspace while the other is home. "
            f"Skills available: {skills}. Use the observation (cup/slot occupancy, what each arm "
            "holds, arm poses) and history to pick the action that makes the most progress. "
            "Prefer skills over general primitives; use home(arm) to clear an arm out of the "
            "way, and wait only if the scene needs settling. Minimize the number of actions. "
            "A result ok flag reports execution, not guaranteed physical success.")


def evaluate(sim, world, task):
    """Every slot must hold a size-matching cup within tolerance for the settle window."""
    slots, success = {}, True
    for _ in range(30):
        sim.hold(task.settle / 30)
        for name, slot in task.slots.items():
            err, cup = min((float(np.linalg.norm(sim.cup_pose(c).translation() - np.array(slot.xyz))), c)
                           for c, spec in task.cups.items() if spec.size == slot.size)
            prev = slots.get(name, {}).get("max_settle_error_m", 0.0)
            slots[name] = {"cup": cup, "error_m": err, "max_settle_error_m": max(prev, err),
                           "pos": sim.cup_pose(cup).translation().tolist()}
            success &= err < task.tol and world.upright(cup)
    return {"success": bool(success), "slots": slots}


def load_library(spec):
    if spec in (None, "handwritten"):
        return HANDWRITTEN
    data = json.loads(Path(spec).read_text())
    return validate_library({**data, "source": data.get("source", "file")})


def run(client, library, task, meshcat=None, max_decisions=60, verbose=True,
        obs_noise=0.0, obs_noise_z=0.0, noise_seed=0):
    if max_decisions <= 0:
        raise ValueError("max_decisions must be positive")
    wall0 = time.perf_counter()
    sim, prim = make_sim(task, meshcat)
    world = World(task, prim, obs_noise, obs_noise_z, noise_seed)
    sim.hold(1.0)
    prompt = policy_prompt(task, library)
    log, error, idle = [], None, 0
    for _ in range(max_decisions):
        if world.done:
            break
        history = [{k: row[k] for k in ("choice", "ok", "info") if k in row} for row in log][-12:]
        obs = world.observe(history)
        options = ground(library, world)
        idle = idle + 1 if set(options) == {"wait"} else 0
        if idle > 3:
            error = "No feasible action: only wait offered, task incomplete"
            break
        descriptions = {k: o.description for k, o in options.items()}
        row = {"observation": obs, "options": {k: o.to_dict() for k, o in options.items()}}
        t_decide = time.perf_counter()
        try:
            if len(options) == 1:
                # Nothing to choose (the Decisions API also rejects a one-choice question):
                # take the only option without a model call. Only reached when nothing but
                # `wait` is feasible; the idle check above still ends a stuck episode.
                (only,) = options
                decision = Decision(only, 1.0, 1.0, {only: 1.0}, 0.0, None, None)
                row["forced"] = True
            else:
                decision = client.next_action(obs, descriptions, task_text=prompt)
            if decision.choice not in options:
                raise DecisionError("Selected action is outside the offered options")
        except DecisionError as exc:
            error = row["error"] = str(exc)
            log.append(row)
            break
        option = options[decision.choice]
        row.update(asdict(decision))
        row.update(kind=option.kind, skill=option.name, binding=option.binding,
                   decision_to_action_s=time.perf_counter() - t_decide)
        t0 = sim.time
        try:
            result = execute(option, world)
        except RuntimeError as exc:
            result = PrimitiveResult(option.key, False, sim.time - t0, str(exc))
        row.update(result=asdict(result), ok=result.ok, info=result.info[:200])
        log.append(row)
        if verbose:
            print(f"[{sim.time:6.1f}s] {decision.choice:34s} ok={result.ok} "
                  f"n_opts={len(options):2d} p_choice={decision.p_choice:.3f} "
                  f"api_conf={decision.api_confidence:.3f}", flush=True)
        if not result.ok:
            error = f"Action failed: {result.name}: {result.info}"
            break
    if not world.done and error is None:
        error = "Decision budget exhausted"
    out = evaluate(sim, world, task)
    api = [r["api_latency_s"] for r in log if "api_latency_s" in r]
    out.update(
        task=task.name, policy="skills", library_source=library.get("source"),
        success=out["success"] and world.done and error is None, error=error,
        sim_time_s=sim.time, wall_time_s=time.perf_counter() - wall0,
        decision_count=len(log),
        skill_decisions=sum(r.get("kind") == "skill" for r in log),
        general_decisions=sum(r.get("kind") == "general" for r in log),
        mean_options=float(np.mean([len(r["options"]) for r in log])) if log else 0.0,
        api_latency_median_s=float(np.median(api)) if api else None,
        library=library, decision_log=log, primitive_log=[asdict(r) for r in prim.log])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="pyramid3", choices=sorted(TASKS))
    ap.add_argument("--skills", default="handwritten",
                    help="'handwritten', 'generated' (author a new library now), or a library JSON path")
    ap.add_argument("--author-model", default="gpt-6-sol")
    ap.add_argument("--json", help="default: results/skill_stack_<task>_<skills>.json")
    ap.add_argument("--html", help="write a self-contained Meshcat replay")
    ap.add_argument("--max-decisions", type=int, default=60)
    ap.add_argument("--timeout", type=float, default=30.0)
    args = ap.parse_args()
    task = get_task(args.task)
    try:
        client = DecisionsClient(timeout=args.timeout)
        if args.skills == "generated":
            from .skill_agent import SkillAuthor
            library, gen_log = SkillAuthor(model=args.author_model).generate(task)
            library = {**library, "generation_log": gen_log}
            tag = "generated"
        else:
            library = load_library(args.skills)
            tag = "handwritten" if args.skills == "handwritten" else Path(args.skills).stem
    except (DecisionError, ValueError) as exc:
        ap.error(str(exc))
    meshcat = None
    if args.html:
        from pydrake.all import StartMeshcat
        meshcat = StartMeshcat()
        meshcat.StartRecording(set_visualizations_while_recording=False)
    out = run(client, library, task, meshcat, args.max_decisions)
    path = Path(args.json or f"results/skill_stack_{task.name}_{tag}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    if meshcat is not None:
        meshcat.StopRecording()
        meshcat.PublishRecording()
        Path(args.html).write_text(meshcat.StaticHtml())
    print(json.dumps({k: v for k, v in out.items()
                      if k not in ("decision_log", "primitive_log", "library")}, indent=2))
    return 0 if out["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
