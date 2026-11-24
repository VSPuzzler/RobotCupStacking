"""Same task, same seeded layouts, same model: agent-only baselines vs the hierarchical system.

Systems (all read exact poses from the simulator; there is no perception model anywhere):
  agent_direct   one agent sends raw commands as JSON                       (agent_stack, mode direct)
  agent_code     one agent writes a Python program against the same calls   (agent_stack, mode code)
  hierarchical   Decisions calls pick among grounded instances of skills from ONE library, authored
                 once by the model and reused on every layout               (skill_agent + skill_stack)
  scripted       hand-written pick and place with the fixed plan; no model and no prompt. A
                 reference for how hard each layout is.

`--hints none` (default) applies to every prompt of every system: the agent baselines, the
skill author and the Decisions selector get interface facts and the scene, and no advice on
how to do the task. `--hints author` restores the original prompts.

The skill library is authored once (`author`), on the nominal layout, and saved to
`<dir>/skill_library.json` together with what it cost. That cost is NOT part of any episode's
token count: the summary lists it on its own line.

One result file per (system, seed): `<dir>/<task>__<system>__s<seed>.json`. A run whose file
exists is skipped, so a batch can be resumed.

    python -m cupstack.compare author                         # once, before any hierarchical run
    python -m cupstack.compare run --system hierarchical --seed 5
    python -m cupstack.compare run --system agent_code --seed 5
    python -m cupstack.compare summary --write
"""
import argparse
import copy
import json
from pathlib import Path
import time

from . import agent_summary
from .agent_llm import CallRecord, ResponsesLLM, summarise, token_counts
from .agent_stack import HINT_MODES, load_env_key
from .agent_stack import run as run_agent
from .decisions import DecisionError, DecisionsClient
from .skill_agent import SkillAuthor
from .skill_stack import policy_prompt
from .skills import validate_library, vocabulary
from .starts import STUDY_SEEDS, with_seed
from .task import TASKS, get_task

SYSTEMS = ("agent_direct", "agent_code", "hierarchical", "scripted")
MODEL = "gpt-6-luna"
OUT = Path("results/compare_luna")
GRIPPER = "pad"
PATTERN = "*__*__s*.json"
LIBRARY_FILE = "skill_library.json"

# ---------------------------------------------------------------------------------------
# Prompts without hints (the originals are skill_agent.AUTHOR_PROMPT and skill_stack.policy_prompt)
# ---------------------------------------------------------------------------------------
# Removed from the author prompt: the feasibility-filter example (supports filled, cup fits), "a cup
# is held if its grasp point coincides with the grasp frame", "use move_to for any horizontal travel
# ... approach a cup or slot from above", "release about 0.004 m above the seat", "after releasing
# rise straight up ... and return the arm home", and "cups are solid cylinders". Kept: the robot
# description, what the selector does, what a library is for, and interface facts.
AUTHOR_PROMPT_NO_HINTS = """You design the action vocabulary for a dual-arm robot (two 7-DoF arms with
parallel-jaw grippers, mounted at world y = -0.5 ("left") and y = +0.5 ("right"), facing the
table centre; world frame in metres, z up, table top at z = 0).

A separate low-level decision policy will, at every step, observe the scene and choose ONE
action from: (a) grounded instances of the skills you write (your parameters bound to concrete
arms, cups and slots, offered only when your preconditions and the system guards hold), and
(b) general primitives that are always offered (wait, home(arm), release(arm), raise(arm)).

Write a compact library of reusable, parameterised skills, built only from the DSL ops below,
that lets the policy complete the task in as few, as reliable decisions as possible. Skills must
be generic over cups and slots (never hard-code an instance name or coordinate) so that the same
library transfers to other pyramid sizes and cup sizes. A skill instance is offered only when
all of its preconditions hold.

Facts about the robot:
- Fingers close along world x. The grasp frame is the midpoint between the fingertips with the
  hand pointing straight down.
- An arm may only move while the other arm is at its home pose (system interlock).
- Primitives report execution success (IK, finger width), not guaranteed task success.

DSL vocabulary (JSON):
{vocabulary}

Task / scene description (JSON):
{scene}

Return JSON: {{"rationale": short design rationale, "skills": [...]}}. In each step set every
field that its op does not use to null."""

_MOVE_LINEAR_ADVICE = "; use it for vertical approach/insertion."


def bare_vocabulary():
    """The DSL description with the one piece of usage advice removed from an op's doc."""
    vocab = copy.deepcopy(vocabulary())
    doc = vocab["ops"]["move_linear"]["doc"]
    if _MOVE_LINEAR_ADVICE not in doc:
        raise RuntimeError("skills.OP_DOC['move_linear'] changed; update compare.bare_vocabulary")
    vocab["ops"]["move_linear"]["doc"] = doc.replace(_MOVE_LINEAR_ADVICE, ".")
    return vocab


class NoHintsAuthor(SkillAuthor):
    def prompt_for(self, task):
        return AUTHOR_PROMPT_NO_HINTS.format(vocabulary=json.dumps(bare_vocabulary(), indent=1),
                                             scene=json.dumps(task.to_dict(), indent=1))


def selector_prompt(task, library, hints="none"):
    """Instructions for the Decisions selector. Without hints it loses: "a slot can only be filled
    after the slots supporting it", "pick the action that makes the most progress", "prefer skills
    over general primitives; use home(arm) to clear an arm out of the way, and wait only if the
    scene needs settling", and "minimize the number of actions"."""
    if hints == "author":
        return policy_prompt(task, library)
    skills = "; ".join(f"{s['name']}: {s['description']}" for s in library["skills"])
    return (f"Goal: {task.description} The task is complete when every slot holds an upright cup of "
            "its size class and no hand is holding a cup. World coordinates are metres, z up. You "
            "control two arms (left, right). Each offered option is either a skill instance (a "
            "parameterised multi-step routine, bound to the arm/cup/slot shown in its key) or a "
            "general primitive. Offered options have passed the skills' preconditions and the system "
            "guards. An arm may only move while the other arm is at its home pose. In the observation, "
            "a slot's supports are the slots whose cups its cup rests on. "
            f"Skills available: {skills}. Choose the next action. "
            "A result ok flag reports execution, not guaranteed physical success.")


# ---------------------------------------------------------------------------------------
# Skill library: authored once, reused on every layout
# ---------------------------------------------------------------------------------------
def _records(model, generation):
    return [CallRecord(model, g["latency_s"], response_id=g.get("response_id"),
                       usage=g.get("usage") or {}, **token_counts(g.get("usage"))) for g in generation]


def author_library(task, model=MODEL, hints="none", author=None):
    """One authoring session (up to 3 attempts, validation errors fed back). Returns the record
    that is saved as skill_library.json; `library` is None if no valid library was produced."""
    author = author or (NoHintsAuthor if hints == "none" else SkillAuthor)(model=model)
    record = {"model": model, "hints": hints, "authored_for_task": task.name,
              "authored_on_starts": {c: list(xy) for c, xy in task.starts.items()},
              "prompt": author.prompt_for(task) if hasattr(author, "prompt_for") else None}
    wall0 = time.perf_counter()
    try:
        library, generation = author.generate(task)
        record.update(library=library, error=None)
    except DecisionError as exc:
        generation = getattr(exc, "log", [])
        record.update(library=None, error=str(exc))
    record.update(generation_log=generation, creation_api=summarise(_records(model, generation)),
                  wall_time_s=time.perf_counter() - wall0)
    return record


class MeteredDecisions:
    """Wraps a DecisionsClient and keeps latency and token counts of every call."""

    def __init__(self, client):
        self.client, self.model, self.records = client, client.model, []

    def next_action(self, observation, options, task_text=None):
        decision = self.client.next_action(observation, options, task_text=task_text)
        usage = getattr(self.client, "last_usage", None) or {}
        self.records.append(CallRecord(self.model, decision.api_latency_s, response_id=decision.response_id,
                                       usage=usage, **token_counts(usage)))
        return decision


def run_hierarchical(task, library, model=MODEL, hints="none", verbose=True, client=None):
    """Decisions policy over an already-authored library. No authoring happens here."""
    from .skill_stack import run as run_skills
    wall0 = time.perf_counter()
    metered = MeteredDecisions(client or DecisionsClient(model=model))
    prompt = selector_prompt(task, library, hints)
    out = run_skills(metered, library, task, verbose=verbose, task_text=prompt)
    out.update(
        stop_reason="task_complete" if out["success"] else "failed",
        sim_time_acting_s=max(0.0, out["sim_time_s"] - 1.0 - task.settle),
        wall_time_s=time.perf_counter() - wall0,
        command_count=len(out["primitive_log"]),
        commands_failed=sum(not r["ok"] for r in out["primitive_log"]),
        api=summarise(metered.records), decision_usage=[r.to_dict() for r in metered.records],
        selector_prompt=prompt)
    return out


def run_scripted(task):
    from .scripted_stack import run as run_script
    wall0 = time.perf_counter()
    out = run_script(verbose=False, task=task)
    log = out["primitive_log"]
    out.update(stop_reason="task_complete" if out["success"] else "failed",
               error=None if out["success"] else "scripted routine did not place every cup",
               sim_time_acting_s=max(0.0, out["sim_time_s"] - 1.0 - task.settle),
               wall_time_s=time.perf_counter() - wall0, decision_count=0, decision_log=[],
               command_count=len(log), commands_failed=sum(not r["ok"] for r in log),
               api=summarise([]))
    return out


def run_system(system, seed, model=MODEL, task_name="pyramid3", hints="none", verbose=True,
               directory=OUT):
    if system not in SYSTEMS:
        raise ValueError(f"system must be one of {SYSTEMS}")
    task = with_seed(get_task(task_name, gripper=GRIPPER), seed)
    if system == "scripted":
        out, model, hints = run_scripted(task), None, "-"          # no model, no prompt
    elif system == "hierarchical":
        path = Path(directory) / LIBRARY_FILE
        if not path.is_file():
            raise SystemExit(f"{path} is missing: run `python -m cupstack.compare author` first")
        record = json.loads(path.read_text())
        if record.get("library") is None:
            raise SystemExit(f"{path} holds no valid library ({record.get('error')})")
        if record["model"] != model or record["hints"] != hints:
            raise SystemExit(f"{path} was authored with model={record['model']} hints={record['hints']}")
        library = validate_library({**record["library"], "source": f"authored-once:{path.name}"})
        out = run_hierarchical(task, library, model, hints, verbose)
    else:
        out = run_agent(ResponsesLLM(model), task, system.removeprefix("agent_"), hints, verbose=verbose)
    out.update(system=system, condition=system, model=model, hints=hints, seed=seed, gripper=task.gripper,
               starts={c: list(xy) for c, xy in task.starts.items()}, perception="exact simulator poses")
    return out


def library_line(directory):
    path = Path(directory) / LIBRARY_FILE
    if not path.is_file():
        return None, "Skill library: not authored yet."
    record = json.loads(path.read_text())
    api = record["creation_api"]
    names = [s["name"] for s in (record.get("library") or {}).get("skills", [])]
    text = (f"Skill library creation, once, NOT included in the per-episode numbers above "
            f"({record['model']}, hints {record['hints']}): {api['calls']} call(s), "
            f"{api['input_tokens']} input tokens, {api['output_tokens']} output tokens "
            f"(of which {api['reasoning_tokens']} reasoning), {api['latency_total_s']} s. "
            + (f"Skills: {', '.join(names)}." if names else f"No valid library: {record.get('error')}"))
    return record, text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("author", help="author the skill library once")
    r = sub.add_parser("run")
    s = sub.add_parser("summary")
    for p in (a, r):
        p.add_argument("--model", default=MODEL)
        p.add_argument("--task", default="pyramid3", choices=sorted(TASKS))
        p.add_argument("--hints", default="none", choices=HINT_MODES, help="applies to every prompt")
    for p in (a, r, s):
        p.add_argument("--dir", default=str(OUT))
    r.add_argument("--system", required=True, choices=SYSTEMS)
    r.add_argument("--seed", type=int, required=True, help=f"0 = fixed starts; the study used {STUDY_SEEDS}")
    s.add_argument("--write", action="store_true")
    args = ap.parse_args()
    directory = Path(args.dir)

    if args.cmd == "summary":
        rows, failures = agent_summary.summarise(agent_summary.load(directory, PATTERN))
        record, line = library_line(directory)
        text = agent_summary.report(rows, failures) + "\n\n" + line
        print(text)
        if args.write:
            (directory / "summary.md").write_text(text + "\n")
            (directory / "summary.json").write_text(json.dumps(
                {"rows": rows, "failures": failures,
                 "skill_library_creation": None if record is None else record["creation_api"]}, indent=2) + "\n")
        return 0

    load_env_key()
    if args.cmd == "author":
        path = directory / LIBRARY_FILE
        if path.exists():
            print(f"{path} exists; delete it to author again")
            return 0
        record = author_library(get_task(args.task, gripper=GRIPPER), args.model, args.hints)
        directory.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        print(json.dumps({"library": record["library"], "error": record["error"],
                          "creation_api": record["creation_api"]}, indent=1))
        print(f"wrote {path}")
        return 0 if record["library"] is not None else 1

    path = directory / f"{args.task}__{args.system}__s{args.seed}.json"
    if path.exists():
        print(f"{path} exists; skipped")
        return 0
    out = run_system(args.system, args.seed, args.model, args.task, args.hints, directory=directory)
    directory.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: out.get(k) for k in ("system", "seed", "model", "hints", "success", "stop_reason",
                                              "error", "decision_count", "command_count", "api")}, indent=1))
    print(f"wrote {path}")
    return 0 if out["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
