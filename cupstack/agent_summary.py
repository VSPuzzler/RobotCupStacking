"""Summarise agent-baseline episodes: one row per (task, condition, hints, model).

Reads every `<task>__agent_<mode>__<hints>__t<trial>.json` in a directory and reports success
counts, model calls, commands, simulated time, API latency and tokens. Costs are left as tokens.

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
    ("task", "task"), ("condition", "condition"), ("hints", "hints"), ("model", "model"),
    ("success", "success"), ("calls_median", "calls / episode"),
    ("commands_median", "commands / episode"), ("commands_refused_total", "refused commands (total)"),
    ("sim_acting_median_s", "sim time acting (s)"), ("api_call_latency_median_s", "API latency / call (s)"),
    ("api_episode_latency_median_s", "API time / episode (s)"),
    ("input_tokens_median", "input tok / episode"), ("output_tokens_median", "output tok / episode"),
    ("reasoning_tokens_median", "of which reasoning"),
)


def load(directory=OUT):
    runs = []
    for path in sorted(Path(directory).glob(PATTERN)):
        run = json.loads(path.read_text())
        run["_file"] = path.name
        runs.append(run)
    return runs


def _median(values, digits=1):
    values = [v for v in values if v is not None]
    return round(statistics.median(values), digits) if values else None


def summarise(runs):
    """-> (rows, failures). Rows are grouped by task / condition / hints / model."""
    groups = defaultdict(list)
    for run in runs:
        groups[(run["task"], run["condition"], run["hints"], run.get("model"))].append(run)
    rows, failures = [], []
    for (task, condition, hints, model), group in sorted(groups.items(), key=lambda kv: str(kv[0])):
        calls = [r["api_latency_s"] for run in group for r in run["decision_log"] if "api_latency_s" in r]
        ok = sum(bool(run["success"]) for run in group)
        rows.append({
            "task": task, "condition": condition, "hints": hints, "model": model,
            "n": len(group), "successes": ok, "success": f"{ok}/{len(group)}",
            "calls_median": _median([run["decision_count"] for run in group]),
            "calls_max": max(run["decision_count"] for run in group),
            "commands_median": _median([run["command_count"] for run in group]),
            "commands_refused_total": sum(run["commands_failed"] for run in group),
            "sim_acting_median_s": _median([run.get("sim_time_acting_s") for run in group]),
            "api_call_latency_median_s": _median(calls, 2),
            "api_episode_latency_median_s": _median([run["api"]["latency_total_s"] for run in group]),
            "input_tokens_median": _median([run["api"]["input_tokens"] for run in group], 0),
            "output_tokens_median": _median([run["api"]["output_tokens"] for run in group], 0),
            "reasoning_tokens_median": _median([run["api"]["reasoning_tokens"] for run in group], 0),
            "input_tokens_total": sum(run["api"]["input_tokens"] for run in group),
            "output_tokens_total": sum(run["api"]["output_tokens"] for run in group),
        })
        failures += [{"file": run["_file"], "stop_reason": run.get("stop_reason"), "error": run.get("error")}
                     for run in group if not run["success"]]
    return rows, failures


def table(rows):
    lines = ["| " + " | ".join(title for _, title in COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    lines += ["| " + " | ".join(str(row[key]) for key, _ in COLUMNS) + " |" for row in rows]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(OUT))
    ap.add_argument("--write", action="store_true", help="write summary.md and summary.json into --dir")
    args = ap.parse_args()
    rows, failures = summarise(load(args.dir))
    text = table(rows)
    if failures:
        text += "\n\nFailed episodes:\n" + "\n".join(
            f"- {f['file']}: {f['stop_reason']}: {f['error']}" for f in failures)
    print(text)
    if args.write:
        Path(args.dir, "summary.md").write_text(text + "\n")
        Path(args.dir, "summary.json").write_text(
            json.dumps({"rows": rows, "failures": failures}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
