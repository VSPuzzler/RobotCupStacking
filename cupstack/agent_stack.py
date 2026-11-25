"""Agent-only baselines: one high-level LLM agent drives the robot directly.

No Decisions API, no primitives, no skills, no feasibility filter. The agent acts through
the four raw calls of `robot_api.RobotAPI` (pose goal -> IK -> controller, finger width,
wait, state) and sees the same privileged scene/state JSON as the other policies.

  --mode direct   the agent replies with commands (JSON); they are executed as given
  --mode code     the agent replies with a Python program written against the same calls

Both are closed loop by default: `direct` is called again after every batch of commands,
`code` is called again when its program ends without completing the task. Single-shot:
`--max-turns 1 --max-commands-per-turn 200` and `--max-replans 0`.

    python -m cupstack.agent_stack --mode direct --task pyramid3 --html direct.html
    python -m cupstack.agent_stack --mode code --task pyramid3 --hints author
    python -m cupstack.agent_stack --mode code --dry-run            # print the prompt, no API call
"""
import argparse
import copy
import json
import os
from pathlib import Path
import time

from .agent_llm import ResponsesLLM, ScriptedLLM, summarise
from .agent_sandbox import _ALLOWED_BUILTINS, ProgramError, check_program, run_program
from .decisions import DecisionError
from .robot_api import (
    DEFAULT_SPEED, MAX_WAIT, SPEED, WORKSPACE, BudgetExceeded, Limits, RobotAPI, RobotHandle,
)
from .scripted_stack import make_sim
from .skill_stack import evaluate
from .task import TASKS, get_task

MODES = ("direct", "code")
HINT_MODES = ("none", "author")
OUT = Path("results/agent_baseline")
HISTORY_SHOWN = 40

INTERFACE = """You control a two-arm robot in a physics simulation and must complete a manipulation task by \
commanding the robot directly. There are no built-in skills: you decide every motion.

World and robot
- World frame in metres, z up. The table top is the plane z = 0.
- Arm "left" is mounted at (0, -0.5, 0) and arm "right" at (0, +0.5, 0); they face each other across the table.
- Each arm ends in a parallel-jaw gripper that always points straight down. The point you command is the \
arm's grasp frame: the midpoint between the two fingertips.
- yaw is the hand's rotation about the vertical axis in radians. With the default yaw (left: pi, right: 0) \
the fingers close along the world x axis.
- Finger separation ranges from 0.10 m (fully open) to 0 (closed). Both hands start open.
- Home grasp-frame positions, where the arms start: left {home_left}, right {home_right}.

Commands
- move_ee(arm, x, y, z, yaw=None, speed={default_speed}): move the arm's grasp frame in a straight line to \
(x, y, z). speed is a fraction ({speed_lo} to {speed_hi}) of the joint speed limits. Before moving, a planner \
solves inverse kinematics along the whole line and checks collisions between the two arms, between an arm and \
the table, and of an arm with itself. It does NOT know about cups: the robot can hit, push or topple them. \
If no valid path exists the command is refused (ok = false) and nothing moves. Only one arm moves at a time; \
the other holds still where it is and is an obstacle.
- set_gripper(arm, width): command the finger separation (0 to 0.10 m) and wait 1 s. The fingers are \
force-limited and stop on contact. Returns the measured separation as finger_width_m.
- wait(seconds): hold still for up to {max_wait:g} s.
Every command returns ok and info. ok means the command was executed, not that it achieved anything useful.
Limits per episode: {max_commands} commands and {max_sim_time:g} simulated seconds.
Workspace box for the grasp frame: x in {box_x}, y in {box_y}, z in {box_z}.

Scene data
- cups: radius_m, height_m, size (class), start_xy. A cup's position is always its centre. \
grasp_offset_above_centre_m is the height above the cup's centre at which the grasp frame must be for the \
fingers to pinch that cup.
- slots: xyz is where a cup's centre must end up; size is the cup class the slot takes; supports are the \
slots whose cups this slot's cup rests on.
- safe_transit_z_m is a grasp-frame height at which a carried cup clears every cup that can be standing \
below it while the task is unfinished.
- In the state, held_by / holding / in_slot / occupant / ready / at_home and all positions are measured \
from the simulator.

Goal
{goal} The task is complete when every slot holds an upright cup of its size class with the cup's centre \
within {tol:g} m of the slot's xyz and no hand is holding a cup; this must still be true {settle:g} s later.
"""

# The procedural advice the hierarchical system's skill author receives (skill_agent.AUTHOR_PROMPT,
# "Physical facts you must respect"), reworded for this interface, plus what its primitives build in
# (transit at the safe height, slower carries). Off by default.
HINTS = """
Guidance
- A cup is held when the grasp frame is at the cup's grasp point (its centre plus its grasp offset) and the \
fingers are closed on it. To grasp: with the hand open, descend vertically onto the grasp point, then close \
the fingers fully.
- Do all horizontal travel at the safe transit height. Approach a cup or a slot from above: move to the point \
above it first, then straight down.
- To place a held cup, lower it until the grasp frame is about 0.004 m above the slot's z plus the cup's grasp \
offset, then open the fingers.
- After releasing, rise straight up before any horizontal motion, then return the arm to its home position: \
the other arm needs the shared space.
- Fill a slot only after the slots that support it, and only with a cup of its size class.
- Carry a held cup at speed 0.5 or less.
"""

DIRECT_FORMAT = """
How you act
You are called repeatedly. On each call you see the scene, the current measured state, the history of the \
commands executed so far with their results, and the note you wrote on your previous call. You do not see \
your earlier replies or reasoning. Reply with JSON:
- note: brief working notes for your next call (plan, progress, what to check).
- commands: up to {k} commands, executed in order. Execution stops at the first command whose ok is false, \
and you are then called again. Each command has op ("move_ee", "set_gripper" or "wait") and the fields that \
op uses; set every other field to null.
- done: true when the task is complete or you can make no further progress. Commands in the same reply are \
executed first.
You have at most {calls} calls in total.
"""

CODE_FORMAT = """
How you act
Reply with JSON containing note (brief working notes) and code: a Python program that is run once, starting \
from the current state.
- Predefined names: robot (robot.move_ee, robot.set_gripper and robot.wait with the signatures above, and \
robot.get_state(), which returns the current measured state as a dict in the format shown under \
"Current state"), scene (the dict shown under "Scene") and math.
- No imports, classes, with-statements or names starting with an underscore. Available builtins: {builtins}, print.
- Commands return dicts and never raise; check result["ok"]. Raise an exception to stop early.
- print() output (first 4000 characters) is shown to you afterwards.
When the program ends, raises or is stopped by a limit and the task is not complete, you are called again \
with your program, its outcome and the new state, and should write a program that continues from there. \
You can write at most {calls} programs in total.
"""

_NULLABLE_NUMBER = {"type": ["number", "null"]}
COMMAND_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["op", "arm", "x", "y", "z", "yaw", "speed", "width", "seconds"],
    "properties": {
        "op": {"type": "string", "enum": ["move_ee", "set_gripper", "wait"]},
        "arm": {"type": ["string", "null"], "enum": ["left", "right", None]},
        "x": _NULLABLE_NUMBER, "y": _NULLABLE_NUMBER, "z": _NULLABLE_NUMBER, "yaw": _NULLABLE_NUMBER,
        "speed": _NULLABLE_NUMBER, "width": _NULLABLE_NUMBER, "seconds": _NULLABLE_NUMBER,
    },
}
DIRECT_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["note", "commands", "done"],
    "properties": {"note": {"type": "string"},
                   "commands": {"type": "array", "items": COMMAND_SCHEMA},
                   "done": {"type": "boolean"}},
}
CODE_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["note", "code"],
    "properties": {"note": {"type": "string"}, "code": {"type": "string"}},
}


# ---------------------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------------------
def build_prefix(task, api, mode, hints="none", max_turns=30, max_commands_per_turn=12, max_replans=3):
    """The part of the prompt that is identical on every call of an episode."""
    text = INTERFACE.format(
        home_left=api.home["left"], home_right=api.home["right"], default_speed=DEFAULT_SPEED,
        speed_lo=SPEED[0], speed_hi=SPEED[1], max_wait=MAX_WAIT,
        max_commands=api.limits.max_commands, max_sim_time=api.limits.max_sim_time,
        box_x=list(WORKSPACE["x"]), box_y=list(WORKSPACE["y"]), box_z=list(WORKSPACE["z"]),
        goal=task.description, tol=task.tol, settle=task.settle)
    if hints == "author":
        text += HINTS
    if mode == "direct":
        text += DIRECT_FORMAT.format(k=max_commands_per_turn, calls=max_turns)
    else:
        text += CODE_FORMAT.format(builtins=", ".join(_ALLOWED_BUILTINS), calls=max_replans + 1)
    return text + "\nScene\n" + json.dumps(task.to_dict(), separators=(",", ":")) + "\n"


def format_command(row):
    args = ", ".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}"
                     for k, v in row["args"].items() if v is not None)
    extra = "".join(f" {k}={row[k]}" for k in ("ee_xyz", "finger_width_m") if k in row)
    status = "ok" if row["ok"] else f"NOT OK: {row['info']}"
    return f"#{row['i']} {row['op']}({args}) -> {status}{extra}"


def build_dynamic(api, note, calls_left, notice="", previous=None):
    """The per-call part: state, command history, the agent's last note (and last program)."""
    log = api.command_log
    shown = log[-HISTORY_SHOWN:]
    head = f"Command history ({len(log)} so far" + \
        (f", last {len(shown)} shown)" if len(shown) < len(log) else ")")
    parts = ["\nCurrent state", json.dumps(api.get_state(), separators=(",", ":")),
             head, *(format_command(r) for r in shown)]
    if previous is not None:
        result = previous["result"]
        outcome = "ran to its end without an exception" if result.completed else result.error
        parts += ["Your previous program", "```python", previous["code"], "```",
                  f"Outcome: {outcome}; the task is not complete.",
                  "Printed output:", result.stdout or "(none)"]
    parts += ["Your previous note", note or "(none: this is your first call)"]
    if notice:
        parts.append(f"System notice: {notice}")
    parts.append(f"Calls left after this one: {calls_left}")
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------------------------------
# The two loops
# ---------------------------------------------------------------------------------------
def _run_command(api, command):
    if not isinstance(command, dict):
        return api.refuse("invalid", {"raw": str(command)[:80]}, "command must be an object")
    op = command.get("op")
    if op == "move_ee":
        return api.move_ee(command.get("arm"), command.get("x"), command.get("y"), command.get("z"),
                           command.get("yaw"), command.get("speed"))
    if op == "set_gripper":
        return api.set_gripper(command.get("arm"), command.get("width"))
    if op == "wait":
        return api.wait(command.get("seconds"))
    return api.refuse("invalid", {"op": str(op)[:40]}, "op must be move_ee, set_gripper or wait")


def _say(verbose, text):
    if verbose:
        print(text, flush=True)


def _run_direct(llm, api, prefix, log, records, max_turns, k, verbose):
    """-> (stop_reason, error)."""
    note, notice, idle = "", "", 0
    for turn in range(max_turns):
        dyn = build_dynamic(api, note, max_turns - turn - 1, notice)
        row = {"turn": turn, "kind": "commands", "prompt": dyn}
        log.append(row)
        try:
            reply, rec = llm.complete_json(prefix + dyn, "robot_commands", DIRECT_SCHEMA)
        except DecisionError as exc:
            row["error"] = str(exc)
            return "api_error", str(exc)
        records.append(rec)
        row.update(reply=reply, **rec.to_dict(), results=[])
        commands = reply.get("commands")
        if not isinstance(commands, list):
            commands = []
        for command in commands[:k]:
            result = _run_command(api, command)
            row["results"].append(result)
            if not result["ok"]:
                break
        dropped = max(0, len(commands) - k)
        notice = f"{dropped} commands beyond the limit of {k} per call were not executed." if dropped else ""
        note = str(reply.get("note", ""))[:2000]
        n_ok = sum(r["ok"] for r in row["results"])
        _say(verbose, f"[{api.sim.time:6.1f}s] call {turn:2d}: {n_ok}/{len(commands)} commands ok, "
                      f"{rec.api_latency_s:5.1f}s API, {rec.input_tokens}+{rec.output_tokens} tok")
        if api.done:
            return "task_complete", None
        if reply.get("done") is True:
            return "agent_done", "Agent declared done before the task was complete"
        idle = 0 if commands else idle + 1
        if idle >= 2:
            return "no_commands", "Agent sent no commands on two consecutive calls"
    return "max_turns", f"Call budget exhausted ({max_turns})"


def _run_code(llm, api, task, prefix, log, records, max_replans, verbose, wall_limit, repair_attempts=3):
    """-> (stop_reason, error)."""
    handle, note, previous = RobotHandle(api), "", None
    for plan in range(max_replans + 1):
        dyn = build_dynamic(api, note, max_replans - plan, previous=previous)
        repair, rejected = "", None
        for attempt in range(repair_attempts):
            row = {"turn": plan, "attempt": attempt, "kind": "program", "prompt": dyn + repair}
            log.append(row)
            try:
                reply, rec = llm.complete_json(prefix + dyn + repair, "robot_program", CODE_SCHEMA)
            except DecisionError as exc:
                row["error"] = str(exc)
                return "api_error", str(exc)
            records.append(rec)
            row.update(reply=reply, **rec.to_dict())
            code = reply.get("code")
            try:
                check_program(code)
                rejected = None
                break
            except ProgramError as exc:
                rejected = row["rejected"] = str(exc)
                repair = (f"\nYour last program was rejected before running: {exc}\nRejected program:\n"
                          f"```python\n{code}\n```\nReturn a corrected full program.\n")
                _say(verbose, f"[{api.sim.time:6.1f}s] program {plan}.{attempt} rejected: {exc}")
        if rejected is not None:
            return "invalid_program", f"No valid program in {repair_attempts} attempts: {rejected}"
        n0 = len(api.command_log)
        result = run_program(code, handle, copy.deepcopy(task.to_dict()), wall_limit)
        row["program"] = result.to_dict()
        row["results"] = api.command_log[n0:]
        note = str(reply.get("note", ""))[:2000]
        n_ok = sum(r["ok"] for r in row["results"])
        _say(verbose, f"[{api.sim.time:6.1f}s] program {plan}: {n_ok}/{len(row['results'])} commands ok, "
                      f"{'completed' if result.completed else result.error}, "
                      f"{rec.api_latency_s:5.1f}s API, {rec.input_tokens}+{rec.output_tokens} tok")
        if api.done:
            return "task_complete", None
        if result.stopped == "budget":
            return "budget", result.error
        previous = {"code": code, "result": result}
    return "max_replans", f"Program budget exhausted ({max_replans + 1} programs)"


def run(llm, task, mode="direct", hints="none", meshcat=None, max_turns=30, max_commands_per_turn=12,
        max_replans=3, limits=None, verbose=True, program_wall_limit=900.0,
        obs_noise=0.0, obs_noise_z=0.0, noise_seed=0):
    if mode not in MODES or hints not in HINT_MODES:
        raise ValueError(f"mode must be one of {MODES} and hints one of {HINT_MODES}")
    wall0 = time.perf_counter()
    sim, prim = make_sim(task, meshcat)
    api = RobotAPI(task, sim, prim, limits, obs_noise, obs_noise_z, noise_seed)
    sim.hold(1.0)
    api.start_clock()
    prefix = build_prefix(task, api, mode, hints, max_turns, max_commands_per_turn, max_replans)
    log, records = [], []
    try:
        if mode == "direct":
            stop, error = _run_direct(llm, api, prefix, log, records, max_turns,
                                      max_commands_per_turn, verbose)
        else:
            stop, error = _run_code(llm, api, task, prefix, log, records, max_replans, verbose,
                                    program_wall_limit)
    except BudgetExceeded as exc:
        stop, error = "budget", str(exc)
    sim_time_acting = api.sim_elapsed
    out = evaluate(sim, api.world, task)            # same success test as the hierarchical policy
    api.refresh_holding()
    hands_empty = all(v is None for v in api.world.holding.values())
    success = bool(out["success"] and hands_empty)
    if success:
        error = None
    elif error is None:
        error = "Stopped as complete, but the final check failed (a cup moved, toppled or is still held)"
    commands = api.command_log
    out.update(
        task=task.name, policy="agent", condition=f"agent_{mode}", mode=mode, hints=hints,
        model=getattr(llm, "model", None), gripper=task.gripper,
        success=success, stop_reason=stop, error=error,
        sim_time_s=sim.time, sim_time_acting_s=sim_time_acting,
        wall_time_s=time.perf_counter() - wall0,
        decision_count=len(records), command_count=len(commands),
        commands_failed=sum(not r["ok"] for r in commands),
        api=summarise(records),
        config={"max_turns": max_turns, "max_commands_per_turn": max_commands_per_turn,
                "max_replans": max_replans, "max_commands": api.limits.max_commands,
                "max_sim_time": api.limits.max_sim_time,
                "reasoning_effort": getattr(llm, "reasoning_effort", None)},
        prompt_prefix=prefix, decision_log=log, command_log=commands)
    return out


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------
def load_env_key(path=".env", name="OPENAI_API_KEY"):
    """Read `name` from a .env file if it is not already set. Tolerates spaces and quotes
    around the value; never prints it."""
    if os.environ.get(name) or not Path(path).is_file():
        return
    for line in Path(path).read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() == name and value.strip().strip("\"'"):
            os.environ[name] = value.strip().strip("\"'")
            return


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=MODES)
    ap.add_argument("--task", default="pyramid3", choices=sorted(TASKS))
    ap.add_argument("--hints", default="none", choices=HINT_MODES,
                    help="none: interface and scene only; author: add the skill author's physical advice")
    ap.add_argument("--gripper", default="pad", choices=("tip", "pad"),
                    help="pad matches the generalisation study (experiments.GRIPPER)")
    ap.add_argument("--model", default="gpt-6-luna",
                    help="same model as the Decisions policy (decisions.DecisionsClient)")
    ap.add_argument("--reasoning-effort", help="passed to the API as reasoning.effort; default: the model's own")
    ap.add_argument("--timeout", type=float, default=180.0, help="seconds per API call")
    ap.add_argument("--max-turns", type=int, default=30, help="direct: maximum agent calls")
    ap.add_argument("--max-commands-per-turn", type=int, default=12, help="direct: commands per call")
    ap.add_argument("--max-replans", type=int, default=3, help="code: programs after the first")
    ap.add_argument("--max-commands", type=int, default=Limits.max_commands)
    ap.add_argument("--max-sim-time", type=float, default=Limits.max_sim_time)
    ap.add_argument("--trial", type=int, default=0, help="index used in the default output name")
    ap.add_argument("--out", help="result JSON; default results/agent_baseline/<task>__agent_<mode>__<hints>__<model>__t<trial>.json")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--html", help="write a self-contained Meshcat replay")
    ap.add_argument("--dry-run", action="store_true", help="print the first prompt and exit; no API call")
    ap.add_argument("--replay", help="re-run the replies saved in this result JSON; no API call")
    args = ap.parse_args()

    task = get_task(args.task, gripper=args.gripper)
    limits = Limits(args.max_commands, args.max_sim_time)
    if args.dry_run:
        sim, prim = make_sim(task)
        api = RobotAPI(task, sim, prim, limits)
        sim.hold(1.0)
        api.start_clock()
        print(build_prefix(task, api, args.mode, args.hints, args.max_turns,
                           args.max_commands_per_turn, args.max_replans)
              + build_dynamic(api, "", (args.max_turns if args.mode == "direct" else args.max_replans + 1) - 1))
        return 0

    path = None
    if args.replay:
        saved = json.loads(Path(args.replay).read_text())
        llm = ScriptedLLM([r["reply"] for r in saved["decision_log"] if "reply" in r],
                          model=f"replay:{saved.get('model')}")
        path = Path(args.out) if args.out else None
    else:
        path = Path(args.out) if args.out else \
            OUT / f"{task.name}__agent_{args.mode}__{args.hints}__{args.model}__t{args.trial}.json"
        if path.exists() and not args.overwrite:
            ap.error(f"{path} exists; choose another --trial / --out or pass --overwrite")
        load_env_key()
        llm = ResponsesLLM(args.model, timeout=args.timeout, reasoning_effort=args.reasoning_effort)

    meshcat = None
    if args.html:
        from pydrake.all import StartMeshcat
        meshcat = StartMeshcat()
        meshcat.StartRecording(set_visualizations_while_recording=False)
    out = run(llm, task, args.mode, args.hints, meshcat, args.max_turns, args.max_commands_per_turn,
              args.max_replans, limits)
    out["trial"] = args.trial
    if meshcat is not None:
        meshcat.StopRecording()
        meshcat.PublishRecording()
        Path(args.html).write_text(meshcat.StaticHtml())
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
        print(f"wrote {path}")
    print(json.dumps({k: out[k] for k in ("task", "condition", "hints", "model", "success", "stop_reason",
                                          "error", "decision_count", "command_count", "commands_failed",
                                          "sim_time_s", "wall_time_s", "api")}, indent=2))
    return 0 if out["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
