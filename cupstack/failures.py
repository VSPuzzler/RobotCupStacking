"""Classify failed comparison episodes into failure modes, from their own logs.

Every episode records state snapshots: the Decisions policy logs the observation it decided on
at every step; the agent baselines log the state shown in every prompt. The classifier
reads the last snapshot and the final slot errors (what the scene looked like when the
episode ended), the command log (refused motions) and the stop reason. Each failed episode
gets one primary mode (what was physically wrong, else why it stopped) plus the terminal
reason (how it ended), counted per condition.

    python -m cupstack.failures              # writes results/comparison/failures.{md,json}
"""
import argparse
import contextlib
import json
from pathlib import Path

import numpy as np

from .compare import OUT, load
from .task import TOL

MODES = {
    "tilted_on_stack": "cup left tilted on the stack (not seated)",
    "knocked_over": "cup knocked over off the pyramid",
    "off_target": "cup released off target (beyond tolerance, upright)",
    "noise_misread": "placed cup misread as out of its slot (observation noise)",
    "motion_infeasible": "next motion refused/infeasible (IK) and never recovered",
    "declared_done": "declared done before the task was complete",
    "no_feasible_action": "stuck: no feasible action left",
    "model_refusal": "Decisions model refused to answer",
    "budget_no_fault": "ran out of budget with no physical fault",
    "other": "other",
}


def snapshots(run):
    """State snapshots in order (Decisions policy: observation per decision; agents: prompt state)."""
    out = []
    for row in run.get("decision_log", []):
        if isinstance(row.get("observation"), dict):
            out.append(row["observation"])
        elif isinstance(row.get("prompt"), str):
            i = row["prompt"].find("Current state\n")
            if i >= 0:
                with contextlib.suppress(ValueError):       # a truncated prompt: skip it
                    out.append(json.JSONDecoder().raw_decode(row["prompt"][i + len("Current state\n"):])[0])
    return out


def terminal(run):
    err = run["metrics"].get("error") or ""
    if "Invalid Decisions response" in err:
        return "model refusal"
    if "only wait offered" in err:
        return "no feasible action"
    if err.startswith("Primitive failed"):
        return "primitive failed"
    if "IK infeasible" in err:
        return "motion IK-infeasible"
    stop = run.get("stop_reason")
    return {"max_turns": "call budget (30)", "max_replans": "program budget (4)",
            "agent_done": "agent declared done"}.get(stop, stop or err[:40] or "settle check failed")


def classify(run):
    """-> (mode key, evidence string)."""
    snaps = snapshots(run)
    last = snaps[-1] if snaps else None
    err = run["metrics"].get("error") or ""
    slots = (last or {}).get("slots", {})
    if last:
        upper = {s: v["xyz"] for s, v in slots.items() if v["xyz"][2] > 0.06}
        for cup, c in last["cups"].items():
            if c.get("upright", True) or c.get("held_by"):
                continue
            xy = np.array(c["xyz"][:2])
            near = [s for s, p in upper.items() if np.linalg.norm(xy - np.array(p[:2])) < 0.03]
            if near and c["xyz"][2] > 0.06:
                return "tilted_on_stack", f"{cup} not upright at {near[0]} (z={c['xyz'][2]:.3f})"
            return "knocked_over", f"{cup} not upright at ({xy[0]:.3f}, {xy[1]:.3f})"
        # Placement is judged on the TRUE final poses (run["slots"]); snapshots of noisy runs
        # hold noisy estimates, and are used only to see what the policy believed.
        final = run.get("slots", {})
        for name, v in final.items():
            if TOL <= v["error_m"] < 0.045:
                return "off_target", f"{v['cup']} ended {v['error_m'] * 1000:.0f} mm from {name}"
        noisy = bool(run["comparison"].get("obs_noise"))
        for name, v in (final.items() if noisy else ()):
            seen = slots.get(name, {})
            if v["error_m"] < TOL and seen and seen.get("occupant") is None:
                return "noise_misread", (f"{v['cup']} truly {v['error_m'] * 1000:.0f} mm from {name}, "
                                         "but the last observation showed the slot empty")
    refused = sum(not c["ok"] for c in run.get("command_log", []))
    if "IK infeasible" in err or refused >= 3:
        held = [c for c, v in (last or {}).get("cups", {}).items() if v.get("held_by")]
        extra = f"; holding {held[0]} when it stopped" if held else ""
        return "motion_infeasible", (f"{refused} refused commands{extra}" if refused else err[:90])
    if run.get("stop_reason") == "agent_done":
        return "declared_done", err[:90]
    if "only wait offered" in err:
        return "no_feasible_action", err[:90]
    if "Invalid Decisions response" in err:
        return "model_refusal", err[:90]
    if run.get("stop_reason") in ("max_turns", "max_replans") or "budget" in err.lower():
        return "budget_no_fault", err[:90]
    return "other", err[:90]


def group_name(run):
    c = run["comparison"]
    name = c["condition"]
    if c["condition"] != "decisions" and c["variant"] != "none":
        name += f"+{c['variant']}"
    if c["model"] != "gpt-6-luna":
        name += f" ({c['model'].replace('gpt-6-', '')})"
    if c.get("obs_noise"):
        name += f" noise {c['obs_noise'] * 1000:g} mm"
    return f"{c['task']} / {name}"


def analyse(runs):
    rows, counts, totals = [], {}, {}
    for run in runs:
        g = group_name(run)
        totals[g] = totals.get(g, 0) + 1
        if run["metrics"]["success"]:
            continue
        mode, evidence = classify(run)
        rows.append({"file": Path(run["_file"]).name, "group": g, "seed": run["comparison"]["seed"],
                     "mode": mode, "terminal": terminal(run), "evidence": evidence})
        counts.setdefault(g, {}).setdefault(mode, 0)
        counts[g][mode] += 1
    return rows, counts, totals


def markdown(rows, counts, totals):
    modes = [m for m in MODES if any(m in c for c in counts.values())]
    head = "| task / condition | episodes | failed | " + " | ".join(MODES[m] for m in modes) + " |"
    lines = [head, "|" + "---|" * (3 + len(modes))]
    for g in sorted(totals):
        c = counts.get(g, {})
        lines.append(f"| {g} | {totals[g]} | {sum(c.values())} | " + " | ".join(str(c.get(m, 0)) for m in modes) + " |")
    lines += ["", "| episode | mode | ended by | evidence |", "|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: (r["group"], r["seed"])):
        lines.append(f"| {r['group']}, seed {r['seed']} | {MODES[r['mode']]} | {r['terminal']} | {r['evidence']} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=str(OUT))
    args = ap.parse_args()
    rows, counts, totals = analyse(load(args.out_dir))
    out = Path(args.out_dir)
    (out / "failures.json").write_text(json.dumps({"episodes": rows, "counts": counts, "totals": totals},
                                                  indent=2) + "\n")
    text = markdown(rows, counts, totals)
    (out / "failures.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
