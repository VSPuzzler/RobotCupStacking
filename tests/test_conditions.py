"""Fast tests: step policy, perception noise, random starts."""
import numpy as np
import pytest

from cupstack.model_driven_stack import CONF_HI, CONF_LO, CONF_STEPS, N_AVG, S_FIXED, step_policy
from cupstack.perception import PerceptionNoise
from cupstack.scenarios import sample_starts


def test_only_motion_options_are_step_limited():
    for cond in ("fixed", "conf", "conf_corr", "matched"):
        assert step_policy(cond, 0.1, "close_gripper") == (None, 1)
        assert step_policy(cond, 0.1, "release") == (None, 1)
    assert step_policy("coarse", 0.1, "lower_to_place") == (None, 1)


def test_fixed_ignores_confidence_conf_scales_with_it():
    assert step_policy("fixed", 0.99, "lower_to_place")[0] == S_FIXED == step_policy("fixed", 0.01, "lower_to_place")[0]
    assert step_policy("conf", CONF_HI, "transport_to_place") == (CONF_STEPS["hi"], 1)
    assert step_policy("conf", (CONF_HI + CONF_LO) / 2, "transport_to_place")[0] == CONF_STEPS["mid"]
    assert step_policy("conf", CONF_LO - 0.01, "transport_to_place")[0] == CONF_STEPS["lo"]
    steps = [step_policy("conf", p, "lower_to_place")[0] or 9 for p in (0.9, 0.5, 0.1)]
    assert steps == sorted(steps, reverse=True)           # lower confidence -> smaller (or equal) step


def test_conf_corr_averages_readings_only_when_unsure():
    assert step_policy("conf_corr", 0.9, "lower_to_place") == (CONF_STEPS["hi"], 1)
    assert step_policy("conf_corr", 0.1, "lower_to_place") == (CONF_STEPS["lo"], N_AVG)
    assert step_policy("conf", 0.1, "lower_to_place")[1] == 1


def test_noise_grows_with_distance_and_averaging_shrinks_it():
    pn = PerceptionNoise(sigma0=0.001, k=0.02, seed=0)
    assert pn.sigma(0.0) == pytest.approx(0.001) and pn.sigma(0.3) == pytest.approx(0.007)
    far = np.array([0.0, 0.0, 0.0]); hand = np.array([0.3, 0, 0])
    one = [np.linalg.norm(pn.read(far, hand)) for _ in range(2000)]
    four = [np.linalg.norm(pn.read(far, hand, n_avg=4)) for _ in range(2000)]
    assert np.mean(four) == pytest.approx(np.mean(one) / 2, rel=0.1)


def test_random_starts_are_deterministic_separated_and_seed0_is_nominal():
    assert sample_starts(0)["cup_left"] == (0.35, -0.30)
    a, b = sample_starts(3), sample_starts(3)
    assert a == b and sample_starts(4) != a
    pts = list(a.values())
    assert all(np.linalg.norm(np.subtract(p, q)) > 0.13 for i, p in enumerate(pts) for q in pts[i + 1:])


def test_wilson_interval_and_exact_mcnemar():
    from cupstack.analysis import mcnemar_exact, wilson
    lo, hi = wilson(3, 3)
    assert lo == pytest.approx(0.438, abs=0.005) and hi == pytest.approx(1.0, abs=1e-9)
    lo, hi = wilson(18, 25)
    assert lo < 18 / 25 < hi
    assert mcnemar_exact(8, 1) == pytest.approx(20 / 512)
    assert mcnemar_exact(0, 0) == 1.0 and mcnemar_exact(5, 5) == 1.0
