"""Summarise episodes: one row per (task, condition, hints, model).

Reads result files written by `agent_stack` (`<task>__agent_<mode>__<hints>__t<trial>.json`) or
by `compare` (`<task>__<system>__s<seed>.json`) and reports success counts, model calls,
commands, simulated time, API latency and tokens. Costs are left as tokens.

"API ... / episode" covers the calls made while the robot acts. A system that also calls a
model before acting (the hierarchical system authoring its skills) reports that separately
under "setup".

    python -m cupstack.agent_summary                       # prints the table
    python -m cupstack.agent_summary --write               # also writes summary.md / summary.json
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

OUT = Path("results/agent_baseline")
PATTERN = "*__agent_*__t*.json"
COLUMNS = (
    ("task", "task"), ("condition", "system"), ("hints", "hints"), ("model", "model"),
    ("success", "success"), ("calls_median", "calls / episode"),
    ("commands_median", "commands / episode"), ("commands_refused_total", "failed commands (total)"),
    ("sim_acting_median_s", "sim time acting (s)"), ("api_call_latency_median_s", "API latency / call (s)"),
    ("api_episode_latency_median_s", "API time / episode (s)"),
    ("input_tokens_median", "input tok / episode"), ("output_tokens_median", "output tok / episode"),
    ("reasoning_tokens_median", "of which reasoning"),
    ("setup_latency_median_s", "setup API time (s)"), ("setup_input_tokens_median", "setup input tok"),
    ("setup_output_tokens_median", "setup output tok"),
)


def load(directory=OUT, pattern=PATTERN):
    runs = []
    for path in sorted(Path(directory).glob(pattern)):
        run = json.loads(path.read_text())
        if not isinstance(run, dict) or "success" not in run:
            continue
        run["_file"] = path.name
        runs.append(run)
    return runs


def _median(values, digits=1):
    values = [v for v in values if v is not None]
    if not values:
        return None
    value = statistics.median(values)
    return int(round(value)) if digits == 0 else round(value, digits)


def summarise(runs):
    """-> (rows, failures). Rows are grouped by task / condition / hints / model."""
    groups = defaultdict(list)
    for run in runs:
        groups[(run["task"], run["condition"], run.get("hints", "-"), run.get("model"))].append(run)
    rows, failures = [], []
    for (task, condition, hints, model), group in sorted(groups.items(), key=lambda kv: str(kv[0])):
        calls = [r["api_latency_s"] for run in group for r in run.get("decision_log", []) if "api_latency_s" in r]
        api = [run.get("api") or {} for run in group]
        setup = [run["setup_api"] for run in group if run.get("setup_api")]
        ok = sum(bool(run["success"]) for run in group)
        rows.append({
            "task": task, "condition": condition, "hints": hints, "model": model,
            "n": len(group), "successes": ok, "success": f"{ok}/{len(group)}",
            "calls_median": _median([run["decision_count"] for run in group]),
            "calls_max": max(run["decision_count"] for run in group),
            "commands_median": _median([run.get("command_count") for run in group]),
            "commands_refused_total": sum(run.get("commands_failed") or 0 for run in group),
            "sim_acting_median_s": _median([run.get("sim_time_acting_s") for run in group]),
            "api_call_latency_median_s": _median(calls, 2),
            "api_episode_latency_median_s": _median([a.get("latency_total_s") for a in api], 2),
            "input_tokens_median": _median([a.get("input_tokens") for a in api], 0),
            "output_tokens_median": _median([a.get("output_tokens") for a in api], 0),
            "reasoning_tokens_median": _median([a.get("reasoning_tokens") for a in api], 0),
            "input_tokens_total": sum(a.get("input_tokens") or 0 for a in api),
            "output_tokens_total": sum(a.get("output_tokens") or 0 for a in api),
            "setup_latency_median_s": _median([s.get("latency_total_s") for s in setup], 2),
            "setup_input_tokens_median": _median([s.get("input_tokens") for s in setup if s.get("calls")], 0),
            "setup_output_tokens_median": _median([s.get("output_tokens") for s in setup if s.get("calls")], 0),
            "setup_input_tokens_total": sum(s.get("input_tokens") or 0 for s in setup),
            "setup_output_tokens_total": sum(s.get("output_tokens") or 0 for s in setup),
        })
        failures += [{"file": run["_file"], "stop_reason": run.get("stop_reason"), "error": run.get("error")}
                     for run in group if not run["success"]]
    return rows, failures


def table(rows):
    def cell(value):
        return "-" if value is None else str(value)
    columns = [(key, title) for key, title in COLUMNS if any(row[key] is not None for row in rows)]
    lines = ["| " + " | ".join(title for _, title in columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(cell(row[key]) for key, _ in columns) + " |" for row in rows]
    return "\n".join(lines)


def report(rows, failures):
    text = table(rows)
    if failures:
        text += "\n\nFailed episodes:\n" + "\n".join(
            f"- {f['file']}: {f['stop_reason']}: {f['error']}" for f in failures)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(OUT))
    ap.add_argument("--pattern", default=PATTERN)
    ap.add_argument("--write", action="store_true", help="write summary.md and summary.json into --dir")
    args = ap.parse_args()
    rows, failures = summarise(load(args.dir, args.pattern))
    text = report(rows, failures)
    print(text)
    if args.write:
        Path(args.dir, "summary.md").write_text(text + "\n")
        Path(args.dir, "summary.json").write_text(
            json.dumps({"rows": rows, "failures": failures}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
