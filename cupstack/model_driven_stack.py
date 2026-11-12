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

from .actions import CARRY_LIFT, MOTION_OPTIONS, PLACE_CLEARANCE, ActionSpace, SubTask
from .decisions import Option
from .ik import top_down_pose
from .decisions import (
    BudgetExceeded, DecisionClient, DecisionError, HeuristicDecisionClient, HttpDecisionClient,
)
from .executor import DualArmSim
from .perception import PerceptionNoise
from .primitives import GRASP_DZ, Z_GRASP, Z_SAFE, Primitives
from .layouts import get_layout
from .scripted_stack import SETTLE, TOL
from .scene import ARM_NAMES, Q_HOME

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


ASSIGN_INSTRUCTIONS = (
    "Two robot arms build a cup pyramid one cup at a time. Choose which arm picks which cup next. Only cups whose "
    "supporting cups are already placed are offered, and only arms that can reach. Prefer the arm closest to the cup.")


def assignment_candidates(sim, prim, layout, remaining, placed):
    """Feasible (arm, cup) pairs: prerequisites placed and the arm can reach pick, grasp and place poses."""
    ik, cands = prim.ik, []
    for cup in remaining:
        if not all(d in placed for d in layout.deps[cup]):
            continue
        cx, cy, _ = sim.cup_pose(cup).translation()
        tx, ty, tz = layout.targets[cup]
        place_pre = tz + GRASP_DZ + PLACE_CLEARANCE + CARRY_LIFT
        for arm in ARM_NAMES:
            other = ARM_NAMES[1 - ARM_NAMES.index(arm)]
            from .scene import HOME_YAW
            ok = all(ik.solve(arm, top_down_pose([x, y, z], HOME_YAW[arm]), Q_HOME[arm], Q_HOME[other]) is not None
                     for x, y, z in ((cx, cy, Z_SAFE), (cx, cy, Z_GRASP), (tx, ty, place_pre)))
            if ok:
                home = ik.fk(arm, Q_HOME[arm]).translation()
                cands.append((arm, cup, float(np.linalg.norm(home[:2] - np.array([cx, cy])))))
    return cands


def choose_assignment(client, sim, prim, layout, remaining, placed):
    """One decision: which (arm, cup) next. Returns (arm, cup, Decision|None, n_candidates)."""
    cands = assignment_candidates(sim, prim, layout, remaining, placed)
    if not cands:
        return None
    state = {"task": "assign", "placed": list(placed), "remaining": list(remaining),
             "cups": {c: {"xy_mm": [round(float(v) * 1000) for v in sim.cup_pose(c).translation()[:2]],
                          "slot_mm": [round(layout.targets[c][0] * 1000), round(layout.targets[c][1] * 1000)]}
                      for c in remaining},
             "candidates": [{"id": f"{a}:{c}", "hand_home_to_cup_xy_mm": round(d * 1000)} for a, c, d in cands]}
    if len(cands) == 1:                    # nothing to decide (and the API needs >= 2 choices): forced
        return cands[0][0], cands[0][1], None, 1
    options = [Option(f"{a}:{c}", f"{a} arm picks {c}") for a, c, _ in cands]
    d = client.decide(ASSIGN_INSTRUCTIONS, state, options)
    chosen = d.choice if d.choice in {o.id for o in options} else options[0].id
    arm, cup = chosen.split(":")
    return arm, cup, d, len(cands)


def pick_disturbance(sim, prim, layout, arm, cup, mag, rng):
    """New (x, y) for an ungrasped cup, `mag` m from where it is: reachable, clear of other cups and the pyramid."""
    from .scene import HOME_YAW
    ik = prim.ik
    other = ARM_NAMES[1 - ARM_NAMES.index(arm)]
    cur = sim.cup_pose(cup).translation()[:2]
    others = [sim.cup_pose(c).translation()[:2] for c in layout.targets if c != cup]
    slots = [np.array(t[:2]) for t in layout.targets.values()]
    for _ in range(30):
        a = rng.uniform(0, 2 * np.pi)
        xy = cur + mag * np.array([np.cos(a), np.sin(a)])
        if (np.any([np.linalg.norm(xy - o) < 0.11 for o in others]) or np.any([np.linalg.norm(xy - s) < 0.12 for s in slots])
                or abs(xy[0]) > 0.7 or abs(xy[1]) > 0.7):
            continue
        if all(ik.solve(arm, top_down_pose([*xy, z], HOME_YAW[arm]), Q_HOME[arm], Q_HOME[other]) is not None
               for z in (Z_SAFE, Z_GRASP)):
            return xy
    return None


def run(client: DecisionClient, condition="coarse", seed=0, noise=False, meshcat=None,
        log_path=None, verbose=True, image=False, layout="pyramid3", disturb=0.0, assign=False):
    assert condition in CONDITIONS
    L = get_layout(layout)
    TARGETS = L.targets
    starts = L.starts(seed)
    sim = DualArmSim(starts, meshcat, camera=image)
    prim = Primitives(sim)
    k = 0.02 if noise is True else float(noise)      # noise: False | True (default slope) | slope k (m/m)
    space = ActionSpace(prim, PerceptionNoise(k=k, seed=1000 + seed) if noise else None)
    sim.hold(1.0)
    wall0 = time.time()
    records, invalid, failed_subtasks, budget_hit = [], 0, [], None
    logf = open(log_path, "w") if log_path else None
    remaining, placed, plan_iter = [c for _, c in L.plan], [], iter(L.plan)
    default_arm = {c: a for a, c in L.plan}
    assignments, disturbances, disturbed = [], [], set()
    rng_d = np.random.default_rng(7000 + seed)

    while remaining:
        if assign:
            try:
                pick = choose_assignment(client, sim, prim, L, remaining, placed)
            except BudgetExceeded as e:
                budget_hit = str(e)
                break
            except DecisionError as e:
                pick = None
                if verbose:
                    print(f"  assignment decision error: {e}")
            if pick is None:
                failed_subtasks.append("assignment")
                break
            arm, cup, ad, ncand = pick
            assignments.append({"cup": cup, "arm": arm, "default_arm": default_arm[cup], "n_candidates": ncand,
                                "forced": ad is None,
                                "p_choice": None if ad is None else round(ad.p_choice, 4),
                                "api_confidence": None if ad is None else ad.confidence,
                                "latency_s": None if ad is None else round(ad.latency_s, 4),
                                "tokens": None if ad is None else ad.usage.get("total_tokens")})
            if logf:
                logf.write(json.dumps({"kind": "assign", **assignments[-1]}) + "\n")
        else:
            arm, cup = next(plan_iter)
        remaining.remove(cup)
        space.start(SubTask(arm, cup, TARGETS[cup]))
        done, fails, same, last = False, 0, 0, None
        for step in range(MAX_DECISIONS_PER_SUBTASK):
            state, options = space.observe(), space.options()
            try:
                img = sim.render_png_b64() if image else None     # fixed scene camera, ground-truth view
                d = client.decide(INSTRUCTIONS + (" An image of the scene is attached." if image else ""),
                                  state, options, img)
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
            dist_info = None
            if disturb and cup not in disturbed and not truth["held"] and truth["hand"][2] > 0.25:
                new_xy = pick_disturbance(sim, prim, L, arm, cup, disturb, rng_d)
                if new_xy is not None:
                    old_xy = sim.cup_pose(cup).translation()[:2]
                    sim.set_cup_xy(cup, new_xy)
                    disturbed.add(cup)
                    dist_info = {"cup": cup, "from": [round(float(v), 4) for v in old_xy],
                                 "to": [round(float(v), 4) for v in new_xy], "mag_m": disturb}
                    disturbances.append(dist_info)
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
                "state": state, "disturbance": dist_info,
            }
            records.append(rec)
            if logf:
                logf.write(json.dumps(rec) + "\n")
            if verbose:
                print(f"[{sim.time:6.1f}s] {arm:5s} {cup:9s} #{step:2d} {chosen:20s} "
                      f"p={rec['p_choice']} step={max_step} ok={res.ok}")
            if space.subtask_done():
                done = True
                placed.append(cup)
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
    out = {"client": client.name, "condition": condition, "seed": seed, "noise": float(noise), "image": bool(image),
           "layout": layout, "disturb": float(disturb), "assign": bool(assign),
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
    out["n_cups_ok"] = sum(v["error_m"] < TOL for v in out["cups"].values())
    out["n_cups"] = len(out["cups"])
    out["disturbances"] = disturbances
    out["assignments"] = assignments
    out["collapsed"] = bool(any(v["error_m"] > 0.05 for v in out["cups"].values()))
    lat = [r["latency_s"] for r in records if r["latency_s"] is not None] + [a["latency_s"] for a in assignments if a["latency_s"] is not None]
    if lat:
        out["latency_s"] = {"median": round(statistics.median(lat), 4), "p95": round(_pct(lat, 0.95), 4),
                            "total": round(sum(lat), 3)}
    out["api_tokens"] = {"calls": getattr(client, "n_calls", 0), "input": getattr(client, "input_tokens", 0),
                         "output": getattr(client, "output_tokens", 0)}
    out["primitive_failures"] = sum(not r["primitive_ok"] for r in records)
    if logf:
        logf.close()
    return out


def make_client(name: str, layout: str = "pyramid3") -> DecisionClient:
    if name == "heuristic":
        return HeuristicDecisionClient()
    if name == "http":   # hard caps: abort runaway runs (six cups need ~2x the budget)
        big = layout == "pyramid6"
        return HttpDecisionClient(max_calls=150 if big else 70, max_total_tokens=95_000 if big else 40_000)
    raise SystemExit(f"unknown client {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--client", choices=["heuristic", "http"], default="heuristic")
    ap.add_argument("--condition", choices=CONDITIONS, default="coarse")
    ap.add_argument("--seed", type=int, default=0, help="0 = nominal fixed layout")
    ap.add_argument("--noise", type=float, nargs="?", const=0.02, default=0.0,
                    help="perception-noise slope k (sigma = 1mm + k*distance); bare flag = 0.02")
    ap.add_argument("--image", action="store_true", help="attach a rendered scene image to every decision")
    ap.add_argument("--layout", default="pyramid3", choices=["pyramid3", "pyramid6"])
    ap.add_argument("--disturb", type=float, default=0.0, help="shift each ungrasped cup this many metres once")
    ap.add_argument("--assign", action="store_true", help="the decision model chooses which arm picks which cup")
    ap.add_argument("--log", help="JSONL decision log")
    ap.add_argument("--json", help="summary JSON")
    ap.add_argument("--html", help="Meshcat recording")
    args = ap.parse_args()
    meshcat = None
    if args.html:
        from pydrake.all import StartMeshcat
        meshcat = StartMeshcat()
        meshcat.StartRecording(set_visualizations_while_recording=False)
    out = run(make_client(args.client, args.layout), args.condition, args.seed, args.noise, meshcat, args.log,
              image=args.image, layout=args.layout, disturb=args.disturb, assign=args.assign)
    if meshcat is not None:
        meshcat.StopRecording(); meshcat.PublishRecording()
        open(args.html, "w").write(meshcat.StaticHtml())
    print(json.dumps({k: v for k, v in out.items() if k not in ("starts", "assignments", "disturbances")}, indent=2))
    if args.json:
        json.dump(out, open(args.json, "w"), indent=2)
    return 0 if out["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
