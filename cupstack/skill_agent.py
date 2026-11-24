"""Higher-level agent: an LLM analyses the scene and writes the skill library.

The author sees the task/scene description and the DSL vocabulary (`skills.vocabulary()`)
and returns skills as strict JSON. Every library is checked by `skills.validate_library`;
on a validation error the author gets the exact error back and may repair it (up to
`attempts` tries). Nothing it writes can run unless it validates, and at run time each
instance still passes the feasibility filter and the IK collision checks.

    python -m cupstack.skill_agent --task pyramid3 --out results/skills/generated_pyramid3.json
"""
import argparse
import json
import os
from pathlib import Path

from .decisions import DecisionError, post_json
from .skills import SkillError, validate_library, vocabulary
from .task import TASKS, get_task

AUTHOR_PROMPT = """You design the action vocabulary for a dual-arm robot (two 7-DoF arms with
parallel-jaw grippers, mounted at world y = -0.5 ("left") and y = +0.5 ("right"), facing the
table centre; world frame in metres, z up, table top at z = 0).

A separate low-level decision policy will, at every step, observe the scene and choose ONE
action from: (a) grounded instances of the skills you write (your parameters bound to concrete
arms, cups and slots, offered only when your preconditions and the system guards hold), and
(b) general primitives that are always offered (wait, home(arm), release(arm), raise(arm)).

Write a compact library of reusable, parameterised skills, built only from the DSL ops below,
that lets the policy complete the task in as few, as reliable decisions as possible. Skills must
be generic over cups and slots (never hard-code an instance name or coordinate) so that the same
library transfers to other pyramid sizes and cup sizes. Use preconditions so that only sensible
instances are offered (this is the feasibility filter: e.g. never offer placing into a slot
whose supports are not filled, or a cup that does not fit).

Physical facts you must respect:
- Fingers close along world x. The grasp frame is the midpoint between the fingertips with the
  hand pointing straight down. A cup is held if its 'grasp' point coincides with the grasp frame.
- move_to performs a safe free-space transit at the task's safe height, so use it for any
  horizontal travel; move_linear only for short (<= 5 cm horizontal) straight moves such as the
  final vertical descent to a grasp or placement. Approach a cup or slot from above (move_to
  with a positive dz, then move_linear down).
- Cups are solid cylinders. Release a held cup a few millimetres (about 0.004 m) above its exact
  seat, i.e. move_linear to the slot's 'grasp' point with dz ~= 0.004, then release.
- After releasing, rise straight up before any horizontal motion and return the arm home:
  the other arm may only move while this arm is home (system interlock).
- Primitives report execution success (IK, finger width), not guaranteed task success.

DSL vocabulary (JSON):
{vocabulary}

Task / scene description (JSON):
{scene}

Return JSON: {{"rationale": short design rationale, "skills": [...]}}. In each step set every
field that its op does not use to null."""

STEP_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["op", "arm", "target", "point", "dx", "dy", "dz", "seconds"],
    "properties": {
        "op": {"type": "string", "enum": ["move_to", "move_linear", "move_delta", "grasp",
                                          "release", "home", "wait"]},
        "arm": {"type": ["string", "null"]}, "target": {"type": ["string", "null"]},
        "point": {"type": ["string", "null"], "enum": ["centre", "top", "grasp", None]},
        "dx": {"type": ["number", "null"]}, "dy": {"type": ["number", "null"]},
        "dz": {"type": ["number", "null"]}, "seconds": {"type": ["number", "null"]},
    },
}
LIBRARY_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["rationale", "skills"],
    "properties": {
        "rationale": {"type": "string"},
        "skills": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["name", "description", "params", "preconditions", "steps"],
            "properties": {
                "name": {"type": "string"}, "description": {"type": "string"},
                "params": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False, "required": ["name", "type"],
                    "properties": {"name": {"type": "string"},
                                   "type": {"type": "string", "enum": ["arm", "cup", "slot"]}}}},
                "preconditions": {"type": "array", "items": {"type": "string"}},
                "steps": {"type": "array", "items": STEP_SCHEMA},
            }}},
    },
}


def _strip_nulls(spec):
    for skill in spec.get("skills", []):
        skill["steps"] = [{k: v for k, v in step.items() if v is not None}
                          for step in skill.get("steps", [])]
    return spec


def _output_text(response):
    if isinstance(response.get("output_text"), str):
        return response["output_text"]
    for item in response.get("output", []):
        if item.get("type") == "message":
            for part in item.get("content", []):
                if part.get("type") == "output_text":
                    return part["text"]
                if part.get("type") == "refusal":
                    raise DecisionError("Skill author refused")
    raise DecisionError("Skill author returned no text output")


class SkillAuthor:
    def __init__(self, api_key=None, model="gpt-6-sol", timeout=180.0, attempts=3):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise DecisionError("Set OPENAI_API_KEY before generating skills")
        self.model, self.timeout, self.attempts = model, timeout, attempts

    def prompt_for(self, task):
        """The authoring prompt (a subclass may supply a different one)."""
        return AUTHOR_PROMPT.format(vocabulary=json.dumps(vocabulary(), indent=1),
                                    scene=json.dumps(task.to_dict(), indent=1))

    def generate(self, task):
        """Returns (validated library, generation log)."""
        prompt = self.prompt_for(task)
        messages = [{"role": "user", "content": prompt}]
        log = []
        for attempt in range(self.attempts):
            payload = {"model": self.model, "input": messages,
                       "text": {"format": {"type": "json_schema", "name": "skill_library",
                                           "strict": True, "schema": LIBRARY_SCHEMA}}}
            response, latency = post_json("responses", payload, self.api_key, self.timeout)
            text = _output_text(response)
            entry = {"attempt": attempt, "latency_s": latency, "response_id": response.get("id"),
                     "usage": response.get("usage")}
            try:
                spec = _strip_nulls(json.loads(text))
                library = validate_library({**spec, "source": "generated", "model": self.model})
            except (ValueError, SkillError) as exc:   # JSONDecodeError is a ValueError
                entry["error"] = str(exc)
                log.append(entry)
                messages += [{"role": "assistant", "content": text},
                             {"role": "user", "content": f"That library is invalid: {exc}. "
                                                         "Return a corrected full library."}]
                continue
            log.append(entry)
            return library, log
        error = DecisionError(f"Skill author produced no valid library in {self.attempts} attempts: "
                              f"{log[-1].get('error')}")
        error.log = log          # keeps the latency and token counts of the failed attempts
        raise error


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="pyramid3", choices=sorted(TASKS))
    ap.add_argument("--model", default="gpt-6-sol")
    ap.add_argument("--out", help="default: results/skills/generated_<task>.json")
    args = ap.parse_args()
    task = get_task(args.task)
    library, log = SkillAuthor(model=args.model).generate(task)
    path = Path(args.out or f"results/skills/generated_{task.name}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**library, "authored_for_task": task.name,
                                "generation_log": log}, indent=2) + "\n")
    print(json.dumps(library, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    raise SystemExit(main())
