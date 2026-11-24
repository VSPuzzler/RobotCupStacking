"""Agent-only baselines: raw robot interface, program sandbox, model client, prompts, and one full
simulation per mode driven by scripted replies (no API calls)."""
import io
import json
from unittest.mock import patch

import pytest

from cupstack.agent_llm import ResponsesLLM, ScriptedLLM, summarise
from cupstack.agent_sandbox import ProgramError, check_program, run_program
from cupstack.agent_stack import build_dynamic, build_prefix, run
from cupstack.robot_api import BudgetExceeded, Limits, RobotAPI, RobotHandle
from cupstack.scripted_stack import make_sim
from cupstack.task import get_task

PLAN = (("left", "cup_left", "s0_0"), ("right", "cup_right", "s0_1"), ("left", "cup_top", "s1_0"))


# ---- raw interface --------------------------------------------------------------------
@pytest.fixture(scope="module")
def api():
    task = get_task("pyramid3", gripper="pad")
    sim, prim = make_sim(task)
    robot = RobotAPI(task, sim, prim)
    sim.hold(0.2)
    robot.start_clock()
    return robot


@pytest.mark.parametrize("call, message", [
    (lambda r: r.move_ee("middle", 0.3, 0.0, 0.3), "arm must be"),
    (lambda r: r.move_ee("left", float("nan"), 0.0, 0.3), "finite"),
    (lambda r: r.move_ee("left", None, 0.0, 0.3), "finite"),
    (lambda r: r.move_ee("left", 0.3, -0.2, 5.0), "outside the workspace"),
    (lambda r: r.move_ee("left", 0.3, -0.2, 0.3, speed=3.0), "speed"),
    (lambda r: r.move_ee("left", 0.3, -0.2, 0.3, yaw="north"), "yaw"),
    (lambda r: r.move_ee("left", 0.3, 0.7, 0.3), "no collision-free IK"),      # far beyond the other arm
    (lambda r: r.set_gripper("left", 0.5), "width"),
    (lambda r: r.set_gripper("both", 0.05), "arm must be"),
    (lambda r: r.wait(60), "seconds"),
    (lambda r: r.refuse("invalid", {"op": "teleport"}, "op must be"), "op must be"),
])
def test_bad_commands_are_refused_and_nothing_moves(api, call, message):
    before, t0 = api.get_state()["arms"], api.sim.time
    result = call(api)
    assert result["ok"] is False and message in result["info"]
    assert api.get_state()["arms"] == before and api.sim.time == t0
    json.dumps(api.command_log, allow_nan=False)          # the log stays JSON-safe


def test_state_matches_hierarchical_observation_and_handle_is_narrow(api):
    state = api.get_state()
    assert set(state) == {"sim_time_s", "task", "cups", "slots", "arms", "slots_remaining"}
    assert state["arms"]["left"]["holding"] is None and state["slots_remaining"] == 3
    handle = RobotHandle(api)
    assert not hasattr(handle, "sim") and not hasattr(handle, "world")
    with pytest.raises(AttributeError):
        handle.sim = None


def test_command_budget_raises():
    task = get_task("pyramid3", gripper="pad")
    sim, prim = make_sim(task)
    robot = RobotAPI(task, sim, prim, Limits(max_commands=2))
    robot.start_clock()
    robot.wait(0.05), robot.wait(0.05)
    with pytest.raises(BudgetExceeded):
        robot.wait(0.05)
    assert not issubclass(BudgetExceeded, Exception)       # `except Exception` cannot swallow it


# ---- sandbox --------------------------------------------------------------------------
class FakeRobot:
    def __init__(self, budget=5):
        self.calls, self.budget = 0, budget

    def wait(self, seconds):
        self.calls += 1
        if self.calls > self.budget:
            raise BudgetExceeded("command budget exhausted")
        return {"ok": True, "info": ""}


@pytest.mark.parametrize("code, message", [
    ("import os", "imports are not allowed"),
    ("from math import pi", "imports are not allowed"),
    ("x = robot.__class__", "starting with '_'"),
    ("__builtins__['open']('f')", "starting with '_'"),
    ("class A:\n    pass", "class definitions"),
    ("try:\n    pass\nexcept:\n    pass", "bare 'except:'"),
    ("with robot as r:\n    pass", "with statements"),
    ("def f(:\n    pass", "syntax error on line 1"),
    ("", "empty"),
])
def test_unsafe_programs_are_rejected_before_running(code, message):
    with pytest.raises(ProgramError, match=message):
        check_program(code)


def test_program_outcomes():
    ok = run_program("print('hi', math.pi > 3, scene['n'])\nrobot.wait(0.1)", FakeRobot(), {"n": 7})
    assert ok.completed and ok.stdout == "hi True 7\n" and ok.error is None
    bug = run_program("a = 1\nb = a / 0\n", FakeRobot(), {})
    assert not bug.completed and "ZeroDivisionError" in bug.error and "line 2: `b = a / 0`" in bug.error
    missing = run_program("open('x')", FakeRobot(), {})
    assert "NameError" in missing.error                      # not in the allowed builtins
    swallow = run_program("while True:\n    try:\n        robot.wait(0.1)\n    except Exception:\n        pass",
                          FakeRobot(budget=3), {})
    assert swallow.stopped == "budget"                       # the program's own handler did not catch it
    spin = run_program("while True:\n    pass", FakeRobot(), {}, wall_limit=0.3)
    assert spin.stopped == "timeout"


# ---- model client ---------------------------------------------------------------------
def _reply(payload, usage):
    class Reply:
        def __enter__(self):
            return io.StringIO(json.dumps({"id": "resp_test", "usage": usage, "output": [
                {"type": "reasoning"},
                {"type": "message", "content": [{"type": "output_text", "text": json.dumps(payload)}]}]}))

        def __exit__(self, *a):
            pass
    return Reply()


def test_client_request_shape_and_usage_accounting():
    usage = {"input_tokens": 900, "input_tokens_details": {"cached_tokens": 600},
             "output_tokens": 300, "output_tokens_details": {"reasoning_tokens": 120}, "total_tokens": 1200}
    schema = {"type": "object"}
    with patch("cupstack.decisions.urlopen", side_effect=[_reply({"note": "n"}, usage)]) as send:
        reply, rec = ResponsesLLM("gpt-6-sol", api_key="k", reasoning_effort="low").complete_json(
            "PROMPT", "robot_commands", schema)
    body = json.loads(send.call_args.args[0].data)
    assert send.call_args.args[0].full_url.endswith("/v1/responses")
    assert body["model"] == "gpt-6-sol" and body["input"] == [{"role": "user", "content": "PROMPT"}]
    assert body["text"]["format"] == {"type": "json_schema", "name": "robot_commands",
                                      "strict": True, "schema": schema}
    assert body["reasoning"] == {"effort": "low"}
    assert reply == {"note": "n"}
    assert (rec.input_tokens, rec.cached_input_tokens, rec.output_tokens, rec.reasoning_tokens) == (900, 600, 300, 120)
    total = summarise([rec, rec])
    assert total["calls"] == 2 and total["input_tokens"] == 1800 and total["reasoning_tokens"] == 240
    with patch("cupstack.decisions.urlopen", side_effect=[_reply({}, {})]) as send:
        ResponsesLLM(api_key="k").complete_json("P", "s", schema)
    assert "reasoning" not in json.loads(send.call_args.args[0].data)   # unset = the model's default


# ---- prompts --------------------------------------------------------------------------
def test_hints_are_off_by_default_and_modes_differ(api):
    bare = build_prefix(api.task, api, "direct")
    hinted = build_prefix(api.task, api, "direct", hints="author")
    code = build_prefix(api.task, api, "code")
    for phrase in ("0.004", "Approach a cup or a slot from above", "Carry a held cup"):
        assert phrase not in bare and phrase not in code and phrase in hinted
    assert '"safe_transit_z_m":0.32' in bare and "does NOT know about cups" in bare
    assert "commands: up to 12" in bare and "robot.get_state()" in code and "robot.get_state()" not in bare
    assert "Decisions" not in bare + hinted + code
    dyn = build_dynamic(api, "", 3)
    assert '"cup_top"' in dyn and "this is your first call" in dyn


# ---- summary --------------------------------------------------------------------------
def test_summary_groups_trials_and_lists_failures(tmp_path):
    from cupstack.agent_summary import load, summarise, table

    def episode(trial, success, calls):
        return {"task": "pyramid3", "condition": "agent_direct", "hints": "none", "model": "m",
                "success": success, "stop_reason": "task_complete" if success else "max_turns",
                "error": None if success else "Call budget exhausted (30)",
                "decision_count": calls, "command_count": 9 * calls, "commands_failed": int(not success),
                "sim_time_acting_s": 30.0 + trial,
                "decision_log": [{"api_latency_s": 2.0 + i} for i in range(calls)],
                "api": {"latency_total_s": 5.0 * calls, "input_tokens": 1000 * calls,
                        "output_tokens": 200 * calls, "reasoning_tokens": 50 * calls}}
    for trial, (success, calls) in enumerate([(True, 3), (True, 3), (False, 5)]):
        (tmp_path / f"pyramid3__agent_direct__none__t{trial}.json").write_text(json.dumps(episode(trial, success, calls)))
    (tmp_path / "summary.json").write_text("{}")                # not an episode: must be ignored
    rows, failures = summarise(load(tmp_path))
    assert len(rows) == 1 and rows[0]["success"] == "2/3" and rows[0]["calls_median"] == 3
    assert rows[0]["input_tokens_total"] == 11000 and rows[0]["commands_refused_total"] == 1
    assert rows[0]["api_call_latency_median_s"] == 3.0          # over all 11 calls
    assert [f["file"] for f in failures] == ["pyramid3__agent_direct__none__t2.json"]
    assert "2/3" in table(rows)


# ---- seeded layouts and the three-system comparison --------------------------------------
def test_seeded_starts_reproduce_the_original_study_layouts():
    from cupstack.starts import MIN_SEP, STUDY_SEEDS, sample_starts, with_seed
    task = get_task("pyramid3", gripper="pad")
    assert len(STUDY_SEEDS) == 25 and with_seed(task, 0) is task and sample_starts(task, 0) == task.starts
    seeded = with_seed(task, 1)
    assert seeded.starts == {"cup_left": (0.4032, -0.3415), "cup_right": (0.4247, 0.3243),
                             "cup_top": (0.5058, -0.1499)}          # as saved by the 25-seed study
    assert seeded.to_dict()["cups"]["cup_top"]["start_xy"] == [0.5058, -0.1499]
    assert task.starts["cup_top"] == (0.50, -0.25) and seeded.slots == task.slots   # only starts change
    assert sample_starts(task, 5) == sample_starts(task, 5) != sample_starts(task, 6)
    points = list(sample_starts(task, 9).values())
    assert all(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 > MIN_SEP
               for i, a in enumerate(points) for b in points[i + 1:])
    with pytest.raises(ValueError):
        sample_starts(get_task("pyramid6"), 3)


class FakeAuthor:
    def __init__(self, fail=False):
        self.fail = fail

    def prompt_for(self, task):
        return "PROMPT"

    def generate(self, task):
        from cupstack.decisions import DecisionError
        from cupstack.skills import HANDWRITTEN
        usage = {"input_tokens": 2000, "output_tokens": 700, "output_tokens_details": {"reasoning_tokens": 300}}
        log = [{"attempt": 0, "latency_s": 2.5, "response_id": "resp_a", "usage": usage}]
        if self.fail:
            error = DecisionError("Skill author produced no valid library in 3 attempts: bad")
            error.log = [dict(log[0], error="bad")] * 3
            raise error
        return {"skills": HANDWRITTEN["skills"], "source": "generated", "model": "m"}, log


class FakePicker:
    """Deterministic selector (place > home > pick) that reports usage like DecisionsClient."""
    model = "m"

    def __init__(self):
        self.task_texts = []

    def next_action(self, observation, options, task_text=None):
        from cupstack.decisions import Decision
        self.task_texts.append(task_text)
        key = sorted(options, key=lambda k: (not k.startswith("place"), not k.startswith("home"),
                                             not k.startswith("pick"), k))[0]
        self.last_usage = {"input_tokens": 500, "output_tokens": 0}
        return Decision(key, 0.9, 0.5, {k: 0.9 if k == key else 0.1 / max(1, len(options) - 1)
                                        for k in options}, 0.2, "resp_d")


def test_library_is_authored_once_and_its_cost_is_kept_apart():
    from cupstack.compare import author_library
    task = get_task("pyramid3", gripper="pad")
    record = author_library(task, "m", "none", author=FakeAuthor())
    assert record["library"]["skills"] and record["error"] is None and record["prompt"] == "PROMPT"
    assert record["creation_api"]["calls"] == 1 and record["creation_api"]["input_tokens"] == 2000
    assert record["creation_api"]["output_tokens"] == 700 and record["creation_api"]["latency_total_s"] == 2.5
    assert record["authored_on_starts"]["cup_top"] == [0.5, -0.25]       # the nominal layout
    failed = author_library(task, "m", "none", author=FakeAuthor(fail=True))
    assert failed["library"] is None and "no valid library" in failed["error"]
    assert failed["creation_api"]["calls"] == 3 and failed["creation_api"]["input_tokens"] == 6000   # still counted
    json.dumps(record, allow_nan=False)


def test_no_hints_reaches_every_prompt_of_the_hierarchical_system():
    from cupstack.compare import NoHintsAuthor, bare_vocabulary, selector_prompt
    from cupstack.skill_agent import SkillAuthor
    from cupstack.skill_stack import policy_prompt
    from cupstack.skills import HANDWRITTEN
    task = get_task("pyramid3", gripper="pad")
    original = SkillAuthor(api_key="k").prompt_for(task)
    bare = NoHintsAuthor(api_key="k").prompt_for(task)
    for advice in ("0.004", "from above", "rise straight up", "supports are not filled", "horizontal travel",
                   "vertical approach", "coincides with the grasp frame"):
        assert advice in original and advice not in bare, advice
    for fact in ("Fingers close along world x", "system interlock", '"move_linear"', '"safe_transit_z_m": 0.32',
                 "as few, as reliable decisions as possible", '"slot_ready"'):
        assert fact in bare, fact
    assert "Refused if the horizontal distance exceeds 5 cm." in bare_vocabulary()["ops"]["move_linear"]["doc"]
    hinted, plain = policy_prompt(task, HANDWRITTEN), selector_prompt(task, HANDWRITTEN, "none")
    assert selector_prompt(task, HANDWRITTEN, "author") == hinted
    for advice in ("Prefer skills", "Minimize the number of actions", "most progress", "can only be filled after",
                   "wait only if"):
        assert advice in hinted and advice not in plain, advice
    assert task.description in plain and "pick: " in plain and "place: " in plain


def test_hierarchical_run_reuses_a_library_and_meters_decisions_on_a_seeded_layout():
    from cupstack.agent_summary import summarise as summarise_runs, table
    from cupstack.compare import run_hierarchical, selector_prompt
    from cupstack.skills import HANDWRITTEN
    from cupstack.starts import with_seed
    task = with_seed(get_task("pyramid3", gripper="pad"), 1)
    picker = FakePicker()
    out = run_hierarchical(task, HANDWRITTEN, "m", "none", verbose=False, client=picker)
    assert out["success"] and out["stop_reason"] == "task_complete", (out["error"], out["slots"])
    n = out["decision_count"]
    assert out["api"] == {**out["api"], "calls": n, "input_tokens": 500 * n, "output_tokens": 0}
    assert out["api"]["latency_total_s"] == pytest.approx(0.2 * n)
    assert "setup_api" not in out                                   # authoring is not part of an episode
    assert set(picker.task_texts) == {selector_prompt(task, HANDWRITTEN, "none")}
    assert out["command_count"] > n and out["sim_time_acting_s"] < out["sim_time_s"]
    out.update(condition="hierarchical", hints="none", model="m", _file="a")
    rows, failures = summarise_runs([out])
    assert rows[0]["success"] == "1/1" and rows[0]["setup_input_tokens_median"] is None and not failures
    assert "setup" not in table(rows)                               # empty columns are not shown
    json.dumps(out, allow_nan=False)


def test_decisions_client_keeps_the_usage_the_api_returns():
    from cupstack.decisions import DecisionsClient
    body = {"id": "r", "usage": {"input_tokens": 321, "output_tokens": 0}, "answers": [{
        "type": "choice", "name": "next_action", "choice": "a", "confidence": 0.7,
        "probabilities": [{"value": "a", "probability": 0.8}, {"value": "b", "probability": 0.2}]}]}

    class Reply:
        def __enter__(self):
            return io.StringIO(json.dumps(body))

        def __exit__(self, *a):
            pass
    client = DecisionsClient(api_key="k")
    with patch("cupstack.decisions.urlopen", side_effect=[Reply()]):
        decision = client.next_action({"x": 1}, {"a": "first", "b": "second"})
    assert decision.choice == "a" and client.last_usage == {"input_tokens": 321, "output_tokens": 0}


# ---- full simulations -----------------------------------------------------------------
def _cup_commands(task, arm, cup, slot):
    """A hand-written pick and place in raw commands: the interface is sufficient for the task."""
    def move(x, y, z, speed=0.5):
        return {"op": "move_ee", "arm": arm, "x": x, "y": y, "z": z, "yaw": None, "speed": speed,
                "width": None, "seconds": None}

    def grip(width):
        return {"op": "set_gripper", "arm": arm, "x": None, "y": None, "z": None, "yaw": None,
                "speed": None, "width": width, "seconds": None}
    zs, off = task.z_safe, task.cups[cup].grasp_dz
    (cx, cy), (tx, ty, tz) = task.starts[cup], task.slots[slot].xyz
    hx, hy, hz = (0.2995, -0.1996 if arm == "left" else 0.1996, 0.2995)
    return [move(hx, hy, zs), move(cx, cy, zs), move(cx, cy, task.cups[cup].height / 2 + off, 0.3),
            grip(0.0), move(cx, cy, zs), move(tx, ty, zs), move(tx, ty, tz + off + 0.004, 0.3),
            grip(0.10), move(tx, ty, zs, 0.3), move(hx, hy, hz)]


def test_direct_agent_builds_pyramid_and_sees_refusals():
    task = get_task("pyramid3", gripper="pad")
    cups = [_cup_commands(task, *p) for p in PLAN]
    bad = dict(cups[0][0], z=5.0)
    llm = ScriptedLLM([
        {"note": "try", "commands": [bad, cups[0][1]], "done": False},      # refused: batch stops
        {"note": "base", "commands": cups[0] + cups[1], "done": False},
        {"note": "top", "commands": cups[2], "done": False},
    ])
    out = run(llm, task, "direct", max_commands_per_turn=40, verbose=False)
    assert out["success"] and out["stop_reason"] == "task_complete", (out["error"], out["slots"])
    assert out["condition"] == "agent_direct" and out["hints"] == "none"
    assert out["decision_count"] == 3 and out["command_count"] == 31 and out["commands_failed"] == 1
    assert len(out["decision_log"][0]["results"]) == 1                      # second command not run
    assert "NOT OK: z=5 is outside the workspace" in llm.prompts[1]         # refusal fed back
    assert "Your previous note\ntry" in llm.prompts[1]
    assert '"occupant":"cup_left"' in llm.prompts[2] and '"slots_remaining":1' in llm.prompts[2]
    assert all(p.startswith(out["prompt_prefix"]) for p in llm.prompts)
    assert max(s["max_settle_error_m"] for s in out["slots"].values()) < 0.01
    assert out["api"]["calls"] == 3 and "api_latency_s" in out["decision_log"][0]
    json.dumps(out, allow_nan=False)


PROGRAM = '''
ZS = scene["safe_transit_z_m"]
HOME = {"left": (0.2995, -0.1996, 0.2995), "right": (0.2995, 0.1996, 0.2995)}

def go(arm, x, y, z, speed=0.5):
    r = robot.move_ee(arm, x, y, z, None, speed)
    if not r["ok"]:
        raise RuntimeError(r["info"])

def pick_place(arm, cup, slot):
    state = robot.get_state()
    cx, cy, cz = state["cups"][cup]["xyz"]
    off = scene["cups"][cup]["grasp_offset_above_centre_m"]
    tx, ty, tz = scene["slots"][slot]["xyz"]
    ex, ey, ez = state["arms"][arm]["ee_xyz"]
    go(arm, ex, ey, ZS); go(arm, cx, cy, ZS); go(arm, cx, cy, cz + off, 0.3)
    robot.set_gripper(arm, 0.0)
    go(arm, cx, cy, ZS); go(arm, tx, ty, ZS); go(arm, tx, ty, tz + off + 0.004, 0.3)
    robot.set_gripper(arm, 0.10)
    go(arm, tx, ty, ZS, 0.3)
    go(arm, HOME[arm][0], HOME[arm][1], HOME[arm][2])

state = robot.get_state()
for slot in sorted(state["slots"]):
    if state["slots"][slot]["occupant"] is None:
        cup = sorted(c for c, v in state["cups"].items() if v["in_slot"] is None)[0]
        pick_place("left" if state["cups"][cup]["xyz"][1] < 0 else "right", cup, slot)
        print("placed", cup, "in", slot)
        STOP_HERE
        state = robot.get_state()
'''


def test_code_agent_repairs_replans_and_builds_pyramid():
    task = get_task("pyramid3", gripper="pad")
    llm = ScriptedLLM([
        {"note": "v0", "code": "import numpy\n" + PROGRAM},                           # rejected statically
        {"note": "v1", "code": PROGRAM.replace("STOP_HERE", "raise ValueError('stop after one cup')")},
        {"note": "v2", "code": PROGRAM.replace("STOP_HERE", "pass")},                 # continues from state
    ])
    out = run(llm, task, "code", verbose=False)
    assert out["success"] and out["stop_reason"] == "task_complete", (out["error"], out["slots"])
    assert out["condition"] == "agent_code" and out["decision_count"] == 3
    rejected, first, second = out["decision_log"]
    assert "imports are not allowed" in rejected["rejected"] and "results" not in rejected
    assert "rejected before running" in llm.prompts[1] and "import numpy" in llm.prompts[1]
    assert first["program"]["completed"] is False and "ValueError: stop after one cup" in first["program"]["error"]
    assert first["program"]["stdout"].startswith("placed cup_left in s0_0")
    assert len(first["results"]) == 10 and len(second["results"]) == 20
    assert "Your previous program" in llm.prompts[2] and "ValueError: stop after one cup (line" in llm.prompts[2]
    assert '"occupant":"cup_left"' in llm.prompts[2]                                   # replans from the new state
    assert second["program"]["completed"] is True
    assert out["command_count"] == 30 and out["commands_failed"] == 0
    json.dumps(out, allow_nan=False)
