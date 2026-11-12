"""Extensions: layouts, disturbance, arm assignment, camera."""
import base64
import io

import numpy as np
import pytest

from cupstack.decisions import HeuristicDecisionClient, Option
from cupstack.layouts import PYRAMID3, PYRAMID6, get_layout, pairwise_min_distance


def test_pyramid6_geometry_and_dependencies():
    L = PYRAMID6
    assert len(L.targets) == 6 and [c for _, c in L.plan] == list(L.targets) or set(c for _, c in L.plan) == set(L.targets)
    z = {c: t[2] for c, t in L.targets.items()}
    assert z["base_l"] == z["base_c"] == z["base_r"] < z["mid_l"] == z["mid_r"] < z["top"]
    placed = []
    for _, cup in L.plan:                                    # the default plan respects every dependency
        assert all(d in placed for d in L.deps[cup]), cup
        placed.append(cup)
    assert get_layout("pyramid3") is PYRAMID3
    assert pairwise_min_distance(L.nominal_starts) > 0.13


def test_pyramid6_random_starts_deterministic_and_separated():
    a, b = PYRAMID6.starts(3), PYRAMID6.starts(3)
    assert a == b and a != PYRAMID6.starts(4)
    assert PYRAMID6.starts(0) == PYRAMID6.nominal_starts
    assert pairwise_min_distance(a) > 0.13


def test_heuristic_assignment_picks_nearest_arm_for_first_ready_cup():
    state = {"task": "assign", "candidates": [
        {"id": "left:cup_left", "hand_home_to_cup_xy_mm": 150}, {"id": "right:cup_left", "hand_home_to_cup_xy_mm": 420},
        {"id": "right:cup_right", "hand_home_to_cup_xy_mm": 160}]}
    opts = [Option(c["id"], "") for c in state["candidates"]]
    assert HeuristicDecisionClient().decide("i", state, opts).choice == "left:cup_left"


@pytest.fixture(scope="module")
def sim_prim():
    from cupstack.executor import DualArmSim
    from cupstack.primitives import Primitives
    sim = DualArmSim(PYRAMID3.nominal_starts)
    return sim, Primitives(sim)


def test_set_cup_xy_moves_cup_and_keeps_it_upright_and_still(sim_prim):
    sim, _ = sim_prim
    sim.set_cup_xy("cup_top", (0.55, -0.20))
    sim.hold(0.3)
    p = sim.cup_pose("cup_top")
    assert p.translation()[:2] == pytest.approx([0.55, -0.20], abs=2e-3)
    assert p.translation()[2] == pytest.approx(0.045, abs=2e-3)
    assert p.rotation().matrix()[2, 2] > 0.99


def test_assignment_candidates_respect_dependencies(sim_prim):
    from cupstack.model_driven_stack import assignment_candidates
    sim, prim = sim_prim
    remaining = list(PYRAMID3.targets)
    c0 = assignment_candidates(sim, prim, PYRAMID3, remaining, [])
    assert {c for _, c, _ in c0} == {"cup_left", "cup_right"}        # top needs both bases first
    assert ("left", "cup_left") in {(a, c) for a, c, _ in c0} and ("right", "cup_right") in {(a, c) for a, c, _ in c0}
    c1 = assignment_candidates(sim, prim, PYRAMID3, ["cup_top"], ["cup_left", "cup_right"])
    assert {c for _, c, _ in c1} == {"cup_top"} and len(c1) >= 1


def test_disturbance_is_reachable_clear_and_of_requested_size(sim_prim):
    from cupstack.model_driven_stack import pick_disturbance
    sim, prim = sim_prim
    xy = pick_disturbance(sim, prim, PYRAMID3, "left", "cup_left", 0.04, np.random.default_rng(0))
    assert xy is not None
    assert np.linalg.norm(xy - sim.cup_pose("cup_left").translation()[:2]) == pytest.approx(0.04, abs=1e-6)


def test_camera_renders_a_decodable_png_if_egl_available():
    from cupstack.executor import DualArmSim
    try:
        sim = DualArmSim(PYRAMID3.nominal_starts, camera=True)
        png = base64.b64decode(sim.render_png_b64())
    except RuntimeError as e:                                  # no EGL in this environment
        pytest.skip(str(e)[:80])
    from PIL import Image
    im = Image.open(io.BytesIO(png))
    assert im.size == (320, 240) and np.asarray(im).std() > 5          # not a blank frame


def test_single_feasible_candidate_is_forced_without_calling_the_api(sim_prim):
    """The Decisions API rejects questions with < 2 choices, so a lone candidate must not be sent."""
    from cupstack.model_driven_stack import choose_assignment
    sim, prim = sim_prim

    class Boom(HeuristicDecisionClient):
        def decide(self, *a, **k):
            raise AssertionError("API must not be called for a single candidate")

    arm, cup, d, n = choose_assignment(Boom(), sim, prim, PYRAMID3, ["cup_top"], ["cup_left", "cup_right"])
    assert cup == "cup_top" and d is None and n == 1
