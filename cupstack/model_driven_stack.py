"""Closed-loop three-cup pyramid driven by a decision client (Progress Update 2).

Per sub-task (arm, cup, slot) the loop is: observe -> list feasible options -> client picks
one -> Drake plans + executes the primitive -> observe, until the sub-task is done or the
decision budget runs out. Every decision is logged (JSONL) with the chosen-action
probability, the API's separate confidence score, latency and the physical outcome.

    python -m cupstack.model_driven_stack --client heuristic --log results/decisions.jsonl
    DECISIONS_API_KEY=... python -m cupstack.model_driven_stack --client http
"""
import argparse
import json
import statistics
import time

import numpy as np

from .actions import ActionSpace, SubTask
from .decisions import BudgetExceeded, DecisionClient, DecisionError, HeuristicDecisionClient, HttpDecisionClient
from .executor import DualArmSim
from .primitives import Primitives
from .scripted_stack import PLAN, SETTLE, START, TARGETS, TOL

MAX_DECISIONS_PER_SUBTASK = 16
MAX_CONSECUTIVE_FAILURES = 3      # abort a sub-task early instead of burning API calls
INSTRUCTIONS = (
    "Robot arm cup-stacking. Place the cup in its target slot. Typical order: approach_pick, "
    "lower_to_grasp, close_gripper, lift, transport_to_place, (align_* nudges if the cup is >3 mm "
    "off its slot), lower_to_place, release, retreat_and_park. Choose the best next primitive.")


def _pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else float("nan")


def run(client: DecisionClient, meshcat=None, log_path=None, verbose=True):
    sim = DualArmSim(START, meshcat)
    prim = Primitives(sim)
    space = ActionSpace(prim)
    sim.hold(1.0)
    wall0 = time.time()
    records, invalid, failed_subtasks, budget_hit = [], 0, [], None
    logf = open(log_path, "w") if log_path else None

    for arm, cup in PLAN:
        space.start(SubTask(arm, cup, TARGETS[cup]))
        done, fails = False, 0
        for step in range(MAX_DECISIONS_PER_SUBTASK):
            state, options = space.observe(), space.options()
            try:
                d = client.decide(INSTRUCTIONS, state, options)
                chosen = d.choice if d.choice in {o.id for o in options} else None
            except BudgetExceeded as e:
                budget_hit = str(e)
                break
            except DecisionError as e:
                d, chosen = None, None
                if verbose:
                    print(f"  decision error: {e}")
            if chosen is None:                       # invalid / failed decision -> safe no-op
                invalid += 1
                chosen = "reobserve"
            t_sim0 = sim.time
            res = space.execute(chosen)
            fails = 0 if res.ok else fails + 1
            rec = {
                "subtask": f"{arm}:{cup}", "step": step, "chosen": chosen,
                "p_choice": None if d is None else round(d.p_choice, 4),
                "api_confidence": None if d is None else d.confidence,
                "latency_s": None if d is None else round(d.latency_s, 4),
                "tokens": None if d is None else d.usage.get("total_tokens"),
                "n_options": len(options), "primitive_ok": res.ok, "info": res.info,
                "sim_dt_s": round(sim.time - t_sim0, 3), "sim_time_s": round(sim.time, 2),
                "probs": None if d is None else {k: round(v, 4) for k, v in d.probs.items()},
                "state": state,
            }
            records.append(rec)
            if logf:
                logf.write(json.dumps(rec) + "\n")
            if verbose:
                print(f"[{sim.time:6.1f}s] {arm:5s} {cup:9s} #{step:2d} {chosen:20s} "
                      f"p={rec['p_choice']} ok={res.ok}")
            if space.subtask_done():
                done = True
                break
            if fails >= MAX_CONSECUTIVE_FAILURES:
                break
        if budget_hit:
            failed_subtasks.append(f"{arm}:{cup} (budget)")
            break
        if not done:
            failed_subtasks.append(f"{arm}:{cup}")
            break

    sim.hold(SETTLE)
    out = {"client": client.name, "sim_time_s": round(sim.time, 2),
           "wall_time_s": round(time.time() - wall0, 1), "cups": {},
           "n_decisions": len(records), "invalid_decisions": invalid,
           "failed_subtasks": failed_subtasks}
    ok = not failed_subtasks
    for cup, (tx, ty, tz) in TARGETS.items():
        p = sim.cup_pose(cup).translation()
        err = float(np.linalg.norm(p - np.array([tx, ty, tz])))
        out["cups"][cup] = {"pos": p.round(4).tolist(), "error_m": round(err, 4)}
        ok &= err < TOL
    out["success"] = bool(ok)
    lat = [r["latency_s"] for r in records if r["latency_s"] is not None]
    if lat:
        out["latency_s"] = {"median": round(statistics.median(lat), 4), "p95": round(_pct(lat, 0.95), 4),
                            "total": round(sum(lat), 3)}
    out["api_tokens"] = {"calls": getattr(client, "n_calls", 0), "input": getattr(client, "input_tokens", 0),
                         "output": getattr(client, "output_tokens", 0)}
    out["primitive_failures"] = sum(not r["primitive_ok"] for r in records)
    if logf:
        logf.close()
    return out


def make_client(name: str) -> DecisionClient:
    if name == "heuristic":
        return HeuristicDecisionClient()
    if name == "http":   # hard caps: a full pyramid needs ~25 calls; abort runaway runs
        return HttpDecisionClient(max_calls=60, max_total_tokens=80_000)
    raise SystemExit(f"unknown client {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--client", choices=["heuristic", "http"], default="heuristic")
    ap.add_argument("--log", help="JSONL decision log")
    ap.add_argument("--json", help="summary JSON")
    ap.add_argument("--html", help="Meshcat recording")
    args = ap.parse_args()
    meshcat = None
    if args.html:
        from pydrake.all import StartMeshcat
        meshcat = StartMeshcat()
        meshcat.StartRecording(set_visualizations_while_recording=False)
    out = run(make_client(args.client), meshcat, args.log)
    if meshcat is not None:
        meshcat.StopRecording(); meshcat.PublishRecording()
        open(args.html, "w").write(meshcat.StaticHtml())
    print(json.dumps(out, indent=2))
    if args.json:
        json.dump(out, open(args.json, "w"), indent=2)
    return 0 if out["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
