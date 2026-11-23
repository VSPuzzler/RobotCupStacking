"""Generalisation experiment: action vocabularies x task variants, live Decisions API.

Conditions (the low-level selector is always the same `gpt-6-luna` Decisions call):
  fixed_plan     task-specific fine-grained primitives, fixed cup order and arms (decision_stack)
  handwritten    human-written pick / place skills + general primitives (skill_stack)
  generated      skills authored by the LLM for *this* task + general primitives
  transfer       skills the LLM authored once for pyramid3, reused unchanged on every task

    python -m cupstack.experiments trial --task pyramid6 --condition transfer
    python -m cupstack.experiments summary
"""
import argparse
import json
from pathlib import Path

from .decisions import DecisionsClient
from .task import TASKS, get_task

OUT = Path("results/generalization")
SKILLS = Path("results/skills")
CONDITIONS = ("fixed_plan", "handwritten", "generated", "transfer")
GRIPPER = "pad"          # every task in this study uses the same patch-contact fingers


def library_for(condition, task, author_model):
    from .skill_agent import SkillAuthor
    from .skill_stack import load_library
    if condition == "handwritten":
        return load_library("handwritten")
    source = "pyramid3" if condition == "transfer" else task.name
    path = SKILLS / f"generated_{source}.json"
    if not path.exists():      # author once, then reuse the saved library
        library, log = SkillAuthor(model=author_model).generate(get_task(source, gripper=GRIPPER))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**library, "authored_for_task": source,
                                    "generation_log": log}, indent=2) + "\n")
    lib = load_library(str(path))
    return {**lib, "source": f"generated:{source}"}


def run_trial(task_name, condition, author_model="gpt-6-sol", max_decisions=None):
    task = get_task(task_name, gripper=GRIPPER)
    client = DecisionsClient()
    if condition == "fixed_plan":
        from .decision_stack import run
        out = run(client, max_decisions=max_decisions or 150, task=task)
    else:
        from .skill_stack import run
        out = run(client, library_for(condition, task, author_model), task,
                  max_decisions=max_decisions or 60)
    out.update(condition=condition, gripper=task.gripper)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{task_name}__{condition}.json"
    path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    return out, path


def _errors(out):
    rows = out.get("slots") or out.get("cups") or {}
    return [v["error_m"] for v in rows.values()]


def summary():
    rows = []
    for path in sorted(OUT.glob("*__*.json")):
        out = json.loads(path.read_text())
        log = out.get("decision_log", [])
        lat = sorted(r["api_latency_s"] for r in log if "api_latency_s" in r)
        p = [r["p_choice"] for r in log if "p_choice" in r]
        errs = _errors(out)
        rows.append({
            "task": out["task"], "condition": out["condition"], "success": out["success"],
            "decisions": out["decision_count"], "sim_time_s": round(out["sim_time_s"], 1),
            "max_error_mm": round(1000 * max(errs), 1) if errs else None,
            "median_api_s": round(lat[len(lat) // 2], 3) if lat else None,
            "mean_p_choice": round(sum(p) / len(p), 3) if p else None,
            "error": out.get("error"),
        })
    order = {c: i for i, c in enumerate(CONDITIONS)}
    tasks = {t: i for i, t in enumerate(TASKS)}
    rows.sort(key=lambda r: (tasks.get(r["task"], 99), order.get(r["condition"], 99)))
    head = "| task | condition | success | decisions | sim time (s) | max error (mm) | median API (s) | mean p_choice |"
    lines = [head, "|" + "---|" * 8]
    for r in rows:
        lines.append(f"| {r['task']} | {r['condition']} | {'yes' if r['success'] else 'no'} | "
                     f"{r['decisions']} | {r['sim_time_s']} | {r['max_error_mm']} | "
                     f"{r['median_api_s']} | {r['mean_p_choice']} |")
    table = "\n".join(lines)
    (OUT / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    (OUT / "summary.md").write_text(table + "\n")
    return rows, table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("trial")
    t.add_argument("--task", required=True, choices=sorted(TASKS))
    t.add_argument("--condition", required=True, choices=CONDITIONS)
    t.add_argument("--author-model", default="gpt-6-sol")
    t.add_argument("--max-decisions", type=int)
    sub.add_parser("summary")
    args = ap.parse_args()
    if args.cmd == "trial":
        out, path = run_trial(args.task, args.condition, args.author_model, args.max_decisions)
        print(json.dumps({k: out[k] for k in ("task", "condition", "success", "error", "decision_count")}))
        print(f"wrote {path}")
        return 0 if out["success"] else 1
    print(summary()[1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
