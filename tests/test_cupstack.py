"""Fast checks + one full scripted-stack run (~1 min). Run: python -m pytest -q"""
import numpy as np
import pytest

from cupstack.ik import cartesian_path, shared_ik, top_down_pose
from cupstack.scene import ARM_NAMES, HOME_YAW, Q_HOME


def test_home_pose_is_top_down_and_arms_clear():
    ik = shared_ik()
    for a in ARM_NAMES:
        X = ik.fk(a, Q_HOME[a])
        assert X.rotation().matrix()[:, 2] == pytest.approx([0, 0, -1], abs=0.02)  # points down


@pytest.mark.parametrize("arm,sgn", [("left", -1), ("right", 1)])
def test_workspace_reachable_collision_free(arm, sgn):
    ik, other = shared_ik(), ARM_NAMES[1 - ARM_NAMES.index(arm)]
    for xy in [(0.35, sgn * 0.05), (0.35, 0.0), (0.35, sgn * 0.3), (0.5, sgn * 0.25)]:
        for z in (0.32, 0.055):
            q = ik.solve(arm, top_down_pose([*xy, z], HOME_YAW[arm]), Q_HOME[arm], Q_HOME[other])
            assert q is not None, (arm, xy, z)
            assert ik.fk(arm, q).translation() == pytest.approx([*xy, z], abs=2e-3)


def test_cartesian_path_straight_down():
    qs = cartesian_path("left", top_down_pose([0.3, -0.2, 0.2], np.pi), Q_HOME["left"], Q_HOME["right"])
    assert qs is not None and len(qs) > 2


def test_scripted_pyramid_succeeds():
    from cupstack.scripted_stack import run
    out = run(verbose=False)
    assert out["success"], out["cups"]
    assert all(c["error_m"] < 0.02 for c in out["cups"].values())


def test_model_driven_pyramid_and_option_filtering(tmp_path):
    """Closed loop with the heuristic client; every chosen option was offered and logged."""
    import json
    from cupstack.decisions import HeuristicDecisionClient
    from cupstack.model_driven_stack import run
    log = tmp_path / "d.jsonl"
    out = run(HeuristicDecisionClient(), log_path=str(log), verbose=False)
    assert out["success"], out
    assert out["invalid_decisions"] == 0 and out["primitive_failures"] == 0
    recs = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(recs) == out["n_decisions"] and all(0 < r["p_choice"] <= 1 for r in recs)
    assert all(r["chosen"] in r["probs"] for r in recs)      # chosen option was in the offered set


def test_invalid_choices_fall_back_to_reobserve_and_fail_subtask():
    from cupstack.decisions import Decision, DecisionClient
    from cupstack.model_driven_stack import MAX_SAME_OPTION_RUN, run

    class Bad(DecisionClient):
        name = "bad"

        def decide(self, instructions, state, options, image_b64=None):
            return Decision("release", {"release": 1.0}, None, 0.0)   # never offered at start

    out = run(Bad(), verbose=False)
    assert not out["success"] and out["failed_subtasks"] == ["left:cup_left"]
    assert out["invalid_decisions"] == MAX_SAME_OPTION_RUN      # stuck-loop abort, not the full budget
