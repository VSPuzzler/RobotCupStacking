"""Closed-loop three-cup pyramid driven by a decision client.

Per sub-task (arm, cup, slot) the loop is: sense -> list feasible options -> client picks one ->
Drake plans + executes the primitive (optionally step-limited by a confidence policy) -> repeat,
until the sub-task is done or the decision budget runs out. Every decision is logged (JSONL) with
the chosen-action probability, the API's separate confidence score, latency, ground truth and the
physical outcome.

Experimental conditions (how far a motion primitive may move before the loop re-observes):
  coarse   - no step limit: each motion is one shot (fewest observations)
  fixed    - constant step S_FIXED for every motion decision
  matched  - constant step S_MATCHED, chosen so total decisions ~ match `conf`
  conf     - step scaled by the chosen option's probability p_choice
  conf_corr- as `conf`, plus N_AVG-reading averaging before low-confidence moves

    python -m cupstack.model_driven_stack --client heuristic --condition conf --seed 3 --noise
"""
import argparse
import json
import statistics
import time

import numpy as np

from .actions import MOTION_OPTIONS, ActionSpace, SubTask
from .decisions import (
    BudgetExceeded, DecisionClient, DecisionError, HeuristicDecisionClient, HttpDecisionClient,
)
from .executor import DualArmSim
from .perception import PerceptionNoise
from .primitives import Primitives
from .scenarios import sample_starts
from .scripted_stack import PLAN, SETTLE, TARGETS, TOL

MAX_DECISIONS_PER_SUBTASK = 36
MAX_CONSECUTIVE_FAILURES = 3      # abort a sub-task early instead of burning API calls
MAX_SAME_OPTION_RUN = 12          # ...or when the same option is chosen this many times in a row
CONDITIONS = ("coarse", "fixed", "matched", "conf", "conf_corr")
S_FIXED, S_MATCHED = 0.15, 0.10   # m
CONF_HI, CONF_LO = 0.65, 0.33     # p_choice thresholds for `conf` policies (terciles of a pilot run, seed 2)
CONF_STEPS = {"hi": None, "mid": 0.15, "lo": 0.05}
N_AVG = 4

INSTRUCTIONS = (
    "Cup-stacking arm; place the cup in its slot. Cup readings are noisy far away (+-15 mm), accurate "
    "close up. Order: approach_pick (<=2x), lower_to_grasp once within ~30 mm, center_over_cup if the "
    "low hand is >5 mm off, close_gripper, transport_to_place, align_* if held cup >4 mm off slot, "
    "lower_to_place, release, retreat_and_park. Pick the best next primitive.")


def step_policy(condition: str, p_choice: float | None, option: str):
    """-> (max_step in m or None, n readings to average). Only motion options are limited."""
    if option not in MOTION_OPTIONS or condition == "coarse":
        return None, 1
    if condition == "fixed":
        return S_FIXED, 1
    if condition == "matched":
        return S_MATCHED, 1
    p = 1.0 if p_choice is None or p_choice != p_choice else p_choice
    tier = "hi" if p >= CONF_HI else ("mid" if p >= CONF_LO else "lo")
    return CONF_STEPS[tier], (N_AVG if condition == "conf_corr" and tier != "hi" else 1)


def _pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else float("nan")


def run(client: DecisionClient, condition="coarse", seed=0, noise=False, meshcat=None,
        log_path=None, verbose=True):
    assert condition in CONDITIONS
    starts = sample_starts(seed)
    sim = DualArmSim(starts, meshcat)
    prim = Primitives(sim)
    k = 0.02 if noise is True else float(noise)      # noise: False | True (default slope) | slope k (m/m)
    space = ActionSpace(prim, PerceptionNoise(k=k, seed=1000 + seed) if noise else None)
    sim.hold(1.0)
    wall0 = time.time()
    records, invalid, failed_subtasks, budget_hit = [], 0, [], None
    logf = open(log_path, "w") if log_path else None

    for arm, cup in PLAN:
        space.start(SubTask(arm, cup, TARGETS[cup]))
        done, fails, same, last = False, 0, 0, None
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
            max_step, n_avg = step_policy(condition, None if d is None else d.p_choice, chosen)
            if n_avg > 1:
                space.sense(n_avg)                   # re-observe and average before moving
            t_sim0 = sim.time
            res = space.execute(chosen, max_step)
            fails = 0 if res.ok else fails + 1
            same = same + 1 if chosen == last else 1
            last = chosen
            truth = space._facts(truth=True)
            rec = {
                "subtask": f"{arm}:{cup}", "step": step, "chosen": chosen,
                "p_choice": None if d is None else round(d.p_choice, 4),
                "api_confidence": None if d is None else d.confidence,
                "latency_s": None if d is None else round(d.latency_s, 4),
                "tokens": None if d is None else d.usage.get("total_tokens"),
                "max_step": max_step, "n_avg": n_avg,
                "n_options": len(options), "primitive_ok": res.ok, "info": res.info,
                "sim_dt_s": round(sim.time - t_sim0, 3), "sim_time_s": round(sim.time, 2),
                "truth_after": {"cup_xyz": [round(float(v), 4) for v in truth["cup"]],
                                "hand_cup_xy_mm": round(truth["hand_cup_xy"] * 1000, 1),
                                "cup_to_target_mm": round(float(np.linalg.norm(
                                    truth["cup"] - np.array(TARGETS[cup]))) * 1000, 1),
                                "held": truth["held"], "gripper": truth["gstate"]},
                "probs": None if d is None else {k: round(v, 4) for k, v in d.probs.items()},
                "state": state,
            }
            records.append(rec)
            if logf:
                logf.write(json.dumps(rec) + "\n")
            if verbose:
                print(f"[{sim.time:6.1f}s] {arm:5s} {cup:9s} #{step:2d} {chosen:20s} "
                      f"p={rec['p_choice']} step={max_step} ok={res.ok}")
            if space.subtask_done():
                done = True
                break
            if fails >= MAX_CONSECUTIVE_FAILURES or same >= MAX_SAME_OPTION_RUN:
                break
        if budget_hit:
            failed_subtasks.append(f"{arm}:{cup} (budget)")
            break
        if not done:
            failed_subtasks.append(f"{arm}:{cup}")
            break

    sim.hold(SETTLE)
    out = {"client": client.name, "condition": condition, "seed": seed, "noise": float(noise),
           "starts": starts, "sim_time_s": round(sim.time, 2),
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
    out["collapsed"] = bool(any(v["error_m"] > 0.05 for v in out["cups"].values()))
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
    if name == "http":   # hard caps: abort runaway runs
        return HttpDecisionClient(max_calls=70, max_total_tokens=40_000)
    raise SystemExit(f"unknown client {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--client", choices=["heuristic", "http"], default="heuristic")
    ap.add_argument("--condition", choices=CONDITIONS, default="coarse")
    ap.add_argument("--seed", type=int, default=0, help="0 = nominal fixed layout")
    ap.add_argument("--noise", type=float, nargs="?", const=0.02, default=0.0,
                    help="perception-noise slope k (sigma = 1mm + k*distance); bare flag = 0.02")
    ap.add_argument("--log", help="JSONL decision log")
    ap.add_argument("--json", help="summary JSON")
    ap.add_argument("--html", help="Meshcat recording")
    args = ap.parse_args()
    meshcat = None
    if args.html:
        from pydrake.all import StartMeshcat
        meshcat = StartMeshcat()
        meshcat.StartRecording(set_visualizations_while_recording=False)
    out = run(make_client(args.client), args.condition, args.seed, args.noise, meshcat, args.log)
    if meshcat is not None:
        meshcat.StopRecording(); meshcat.PublishRecording()
        open(args.html, "w").write(meshcat.StaticHtml())
    print(json.dumps({k: v for k, v in out.items() if k != "starts"}, indent=2))
    if args.json:
        json.dump(out, open(args.json, "w"), indent=2)
    return 0 if out["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
