"""API contract checks and a full simulation with a deterministic API test double."""
import json
from unittest.mock import patch

import pytest

from cupstack.decisions import DecisionError, DecisionsClient, parse_answer


def response(choice="lift", confidence=0.61):
    return {"id": "dec_test", "answers": [{
        "type": "choice", "name": "next_action", "choice": choice,
        "confidence": confidence,
        "probabilities": [{"value": "lift", "probability": 0.8},
                          {"value": "reobserve", "probability": 0.2}],
    }]}


def test_scores_are_independent_and_request_uses_official_schema():
    class Reply:
        def __enter__(self):
            import io
            return io.StringIO(json.dumps(response()))

        def __exit__(self, *args):
            pass

    with patch("cupstack.decisions.urlopen", return_value=Reply()) as send:
        decision = DecisionsClient(api_key="test-key").next_action(
            {"sim_time_s": 1.0}, {"lift": "Lift the cup", "reobserve": "Observe"})
    body = json.loads(send.call_args.args[0].data)
    assert body["model"] == "gpt-6-luna"
    assert body["questions"][0]["name"] == "next_action"
    assert body["questions"][0]["choices"][0]["value"] == "lift"
    assert body["input"][0]["content"][1]["data"] == {"sim_time_s": 1.0}
    assert decision.p_choice == 0.8
    assert decision.api_confidence == 0.61


@pytest.mark.parametrize("change", [
    {"choice": "arbitrary_motion"}, {"type": "refusal"},
    {"confidence": float("nan")}, {"confidence": -0.1},
    {"probabilities": [{"value": "lift", "probability": 0.8}]},
    {"probabilities": [{"value": "lift", "probability": 0.8},
                       {"value": "reobserve", "probability": 0.8}]},
])
def test_reject_invalid_answers(change):
    data = response()
    data["answers"][0].update(change)
    with pytest.raises(DecisionError):
        parse_answer(data, {"lift", "reobserve"})


def test_transport_error_is_not_executed():
    from urllib.error import HTTPError
    with patch("cupstack.decisions.urlopen", side_effect=HTTPError("url", 401, "Unauthorized", {}, None)):
        with pytest.raises(DecisionError, match="HTTP 401"):
            DecisionsClient(api_key="test-key").next_action({}, {"lift": "Lift", "reobserve": "Observe"})


class TestSelector:
    """Chooses useful offered actions; does not impersonate a live model result."""
    __test__ = False

    def next_action(self, observation, options):
        from cupstack.decisions import Decision
        for action in ("park", "retreat", "release", "grasp", "lower", "lift", "transport", "approach"):
            if action in options:
                return Decision(action, 0.8, 0.61,
                                {key: 0.8 if key == action else 0.2 / (len(options) - 1)
                                 for key in options}, 0.0)
        raise AssertionError(options)


def test_closed_loop_fixed_start_pyramid():
    from cupstack.decision_stack import run
    out = run(TestSelector(), verbose=False)
    assert out["success"], out
    assert out["error"] is None
    assert out["decision_count"] == 27
    for row in out["decision_log"]:
        assert row["choice"] in row["options"]
        assert row["result"]["ok"]
        assert row["p_choice"] == 0.8
        assert row["api_confidence"] == 0.61
        assert row["arm"] == row["observation"]["active_arm"]
        assert row["cup"] == row["observation"]["active_cup"]
        for previous in row["observation"]["history"]:
            assert previous["arm"] in ("left", "right")
            assert previous["cup"] in out["start"]
    times = [row["observation"]["sim_time_s"] for row in out["decision_log"]]
    assert all(b > a for a, b in zip(times, times[1:]))
    assert all(c["max_settle_error_m"] < 0.02 for c in out["cups"].values())
    # Also ensure the entire trial is serializable for the CLI log.
    json.dumps(out, allow_nan=False)


def test_budget_exhaustion_and_api_failure_are_logged():
    from cupstack.decision_stack import run
    from cupstack.decisions import Decision

    class ReobserveOnly:
        def next_action(self, observation, options):
            return Decision("reobserve", 0.7, 0.4, {}, 0.0)

    out = run(ReobserveOnly(), max_decisions=1, verbose=False)
    assert not out["success"]
    assert out["error"] == "Decision budget exhausted"

    class InvalidChoice:
        def next_action(self, observation, options):
            return Decision("not_offered", 0.7, 0.4, {}, 0.0)

    out = run(InvalidChoice(), verbose=False)
    assert not out["success"]
    assert "outside" in out["error"]
    assert not out["primitive_log"]
    assert "error" in out["decision_log"][0]


def test_options_guard_release_and_preserve_baseline_descent_steps():
    from cupstack.decision_stack import PrimitiveOptions

    policy = PrimitiveOptions(None)
    observation = {
        "active_arm": "left", "active_cup": "cup_left",
        "arms": {"left": {"ee_xyz": [0.35, -0.30, 0.3195]}},
        "cups": {"cup_left": {"xyz": [0.35, -0.30, 0.045]}},
    }
    options = policy.options(observation)
    assert "release" not in options and "grasp" not in options
    assert "approach" not in options
    assert options["lower"].kwargs["dz"] == pytest.approx(0.265)

    policy.holding = True
    observation["arms"]["left"]["ee_xyz"] = [0.35, -0.05, 0.1745]
    options = policy.options(observation)
    assert "release" not in options
    assert "transport" not in options
    assert options["lower"].kwargs["dz"] == pytest.approx(0.116)

    observation["arms"]["left"]["ee_xyz"] = [0.35, -0.05, 0.059]
    assert "release" in policy.options(observation)
    assert "transport" not in policy.options(observation)
    observation["arms"]["left"]["ee_xyz"] = [0.35, -0.10, 0.059]
    assert "release" not in policy.options(observation)


def test_failed_action_does_not_advance_state_and_cleanup_is_ordered():
    from cupstack.decision_stack import Option, PrimitiveOptions
    from cupstack.primitives import PrimitiveResult

    policy = PrimitiveOptions(None)
    grasp = Option("grasp", {}, "")
    policy.update(grasp, PrimitiveResult("grasp", False, 1.0))
    assert not policy.holding and policy.index == 0
    policy.update(grasp, PrimitiveResult("grasp", True, 1.0))
    assert policy.holding
    policy.update(Option("release", {}, ""), PrimitiveResult("release", True, 0.8))
    obs = {"active_arm": "left", "active_cup": "cup_left",
           "arms": {"left": {"ee_xyz": [0.35, -0.05, 0.059]}},
           "cups": {"cup_left": {"xyz": [0.35, -0.05, 0.045]}}}
    assert set(policy.options(obs)) == {"retreat", "reobserve"}
    policy.update(Option("park", {}, ""), PrimitiveResult("park", True, 1.0))
    assert policy.index == 0
    policy.update(Option("retreat", {}, ""), PrimitiveResult("retreat", True, 1.0))
    assert set(policy.options(obs)) == {"park", "reobserve"}
    policy.update(Option("park", {}, ""), PrimitiveResult("park", True, 1.0))
    assert policy.index == 1 and not policy.released and not policy.retreated


def test_execution_exception_is_logged(monkeypatch):
    from cupstack.decision_stack import run
    from cupstack.primitives import Primitives

    def fail(*args, **kwargs):
        raise RuntimeError("Planning failed")

    monkeypatch.setattr(Primitives, "approach", fail)
    out = run(TestSelector(), verbose=False)
    assert not out["success"]
    assert "Planning failed" in out["error"]
    assert out["decision_count"] == 1
    assert not out["decision_log"][0]["result"]["ok"]
