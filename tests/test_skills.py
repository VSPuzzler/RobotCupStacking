"""Skill DSL validation, feasibility filtering, task geometry, skill-author contract, and one
full simulation of the hierarchical policy with a deterministic selector."""
import copy
import io
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from cupstack.skills import HANDWRITTEN, SkillError, ground, validate_library, vocabulary
from cupstack.task import TASKS, get_task, pyramid3


def _lib():
    return copy.deepcopy({"skills": HANDWRITTEN["skills"]})


@pytest.mark.parametrize("mutate, message", [
    (lambda s: s["skills"][0]["steps"][0].update(op="teleport"), "op must be"),
    (lambda s: s["skills"][0]["steps"][0].update(arm="cup"), "type arm"),
    (lambda s: s["skills"][0]["steps"][2].update(target="ghost"), "parameter"),
    (lambda s: s["skills"][0]["steps"][0].update(dz=2.0), "outside"),
    (lambda s: s["skills"][0]["steps"][0].update(dz=float("nan")), "finite"),
    (lambda s: s["skills"][0]["preconditions"].append("levitating(cup)"), "unknown predicate"),
    (lambda s: s["skills"][0]["preconditions"].append("holding(cup, arm)"), "type arm"),
    (lambda s: s["skills"][0]["preconditions"].append("hand_empty(arm"), "cannot parse"),
    (lambda s: s["skills"].append(copy.deepcopy(s["skills"][0])), "unique"),
    (lambda s: s["skills"][0].update(name="home"), "invalid skill name"),
    (lambda s: s["skills"][1]["steps"][2].update(op="grasp", target="slot"), "type cup"),
])
def test_invalid_libraries_are_rejected(mutate, message):
    spec = _lib()
    mutate(spec)
    with pytest.raises(SkillError, match=message):
        validate_library(spec)


def test_handwritten_library_and_vocabulary_are_valid():
    assert validate_library(_lib())["skills"] == HANDWRITTEN["skills"]
    json.dumps(vocabulary())


def test_committed_generated_libraries_validate():
    paths = sorted(Path("results/skills").glob("generated_*.json"))
    assert paths, "expected at least one committed LLM-authored library"
    for path in paths:
        data = json.loads(path.read_text())
        assert validate_library(data)["skills"]


def test_pyramid3_task_matches_original_experiment():
    from cupstack.scripted_stack import PLAN, START, TARGETS
    t = pyramid3()
    assert TARGETS == {"cup_left": (0.35, -0.05, 0.045), "cup_right": (0.35, 0.05, 0.045),
                       "cup_top": (0.35, 0.0, 0.135)}
    assert START == t.starts and PLAN == t.plan and t.z_safe == pytest.approx(0.32)
    assert t.gripper == "tip"
    assert t.cups["cup_left"].grasp_dz == pytest.approx(0.01)


def test_task_geometry_scales():
    p6 = get_task("pyramid6")
    assert len(p6.slots) == 6 and p6.slots["s2_0"].supports == ("s1_0", "s1_1")
    assert p6.slots["s2_0"].xyz[2] == pytest.approx(0.225)
    mixed = get_task("pyramid3_mixed")
    assert mixed.slots["s1_0"].size == "small"
    assert mixed.slots["s1_0"].xyz[2] == pytest.approx(0.09 + 0.035)
    small = get_task("pyramid3_small")
    assert small.cups["cup_top"].grasp_dz == pytest.approx(0.015)
    assert get_task("pyramid3", gripper="pad").gripper == "pad"
    for name in TASKS:
        task = get_task(name)
        for cup in task.cups:
            assert task.slots[task.assignment[cup]].size == task.cups[cup].size


class FakeWorld:
    """Symbolic state only: enough for `ground` without a simulator."""
    def __init__(self, task, filled=(), holding=None, away=()):
        self.task, self.filled = task, set(filled)
        self.holding = {"left": None, "right": None, **(holding or {})}
        self.away = set(away)

    def other(self, arm):
        return "right" if arm == "left" else "left"

    def at_home(self, arm):
        return arm not in self.away

    def xy(self, e):
        return np.array(self.task.starts[e] if e in self.task.cups else self.task.slots[e].xyz[:2])

    def predicate(self, name, a):
        if name == "hand_empty": return self.holding[a[0]] is None
        if name == "holding": return self.holding[a[0]] == a[1]
        if name == "at_home": return self.at_home(a[0])
        if name == "other_arm_home": return self.at_home(self.other(a[0]))
        if name == "cup_free": return a[0] not in self.holding.values()
        if name == "slot_empty": return a[0] not in self.filled
        if name == "slot_ready": return all(s in self.filled for s in self.task.slots[a[0]].supports)
        if name == "fits": return self.task.cups[a[0]].size == self.task.slots[a[1]].size
        if name == "reachable":
            from cupstack.task import arm_reaches
            return arm_reaches(a[0], self.xy(a[1]))
        raise AssertionError(name)


def test_feasibility_filter():
    task = get_task("pyramid3_mixed")
    options = ground(HANDWRITTEN, FakeWorld(task))
    # Each arm can only pick cups on its own side.
    assert "pick(left,cup_a)" in options and "pick(left,cup_c)" not in options
    assert "pick(right,cup_c)" in options and "pick(right,cup_a)" not in options
    assert not any(k.startswith("place") for k in options)
    # Holding the small cup: only the (ready) small slot is offered; it is not ready yet.
    w = FakeWorld(task, holding={"left": "cup_b"}, away={"left"})
    assert not any(k.startswith("place") for k in ground(HANDWRITTEN, w))
    w.filled = {"s0_0", "s0_1"}
    opts = ground(HANDWRITTEN, w)
    assert [k for k in opts if k.startswith("place")] == ["place(left,cup_b,s1_0)"]
    # Shared-workspace interlock: the right arm cannot move while the left is out.
    assert not any(k.startswith(("pick(right", "raise(right")) for k in opts)
    assert {"home(left)", "release(left)", "wait"} <= set(opts)


def _responses_reply(text):
    class Reply:
        def __enter__(self):
            return io.StringIO(json.dumps({"id": "resp_test", "output": [
                {"type": "message", "content": [{"type": "output_text", "text": text}]}]}))

        def __exit__(self, *a):
            pass
    return Reply()


def test_skill_author_repairs_invalid_library():
    from cupstack.skill_agent import SkillAuthor
    bad = {"rationale": "", "skills": [{**copy.deepcopy(HANDWRITTEN["skills"][0]), "name": "Bad Name"}]}
    good = {"rationale": "ok", "skills": copy.deepcopy(HANDWRITTEN["skills"])}
    for s in good["skills"]:
        for step in s["steps"]:
            for k in ("arm", "target", "point", "dx", "dy", "dz", "seconds"):
                step.setdefault(k, None)
    replies = [_responses_reply(json.dumps(bad)), _responses_reply(json.dumps(good))]
    with patch("cupstack.decisions.urlopen", side_effect=replies) as send:
        library, log = SkillAuthor(api_key="k", attempts=2).generate(get_task("pyramid6"))
    assert [s["name"] for s in library["skills"]] == ["pick", "place"]
    assert "error" in log[0] and "error" not in log[1]
    first, second = (json.loads(c.args[0].data) for c in send.call_args_list)
    assert first["text"]["format"]["strict"] is True
    assert "s2_0" in first["input"][0]["content"]          # scene description is in the prompt
    assert "invalid" in second["input"][-1]["content"]      # error fed back for repair


class Greedy:
    """Deterministic selector: place > home > pick, alphabetical (lower rows first)."""
    __test__ = False

    def next_action(self, observation, options, task_text=None):
        from cupstack.decisions import Decision
        key = sorted(options, key=lambda k: (not k.startswith("place"), not k.startswith("home"),
                                             not k.startswith("pick"), k))[0]
        return Decision(key, 0.9, 0.5, {k: 0.9 if k == key else 0.1 / (len(options) - 1)
                                        for k in options}, 0.0)


def test_hierarchical_policy_builds_mixed_size_pyramid():
    from cupstack.skill_stack import run
    out = run(Greedy(), HANDWRITTEN, get_task("pyramid3_mixed"), verbose=False)
    assert out["success"], (out["error"], out["slots"])
    assert out["slots"]["s1_0"]["cup"] == "cup_b"      # the small cup went on top
    assert out["decision_count"] <= 8
    for row in out["decision_log"]:
        assert row["choice"] in row["options"]
    json.dumps(out, allow_nan=False)
