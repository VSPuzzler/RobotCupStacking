"""Paired comparison: seeded scenes, metrics, statistics, and one offline paired sweep
(skills driven by a deterministic selector, agent_code by a scripted program)."""
import json

import pytest

from cupstack import compare
from cupstack.agent_llm import ScriptedLLM
from cupstack.decisions import Decision, parse_answer
from cupstack.task import TASKS, get_task, randomize_starts, starts_valid

from test_agent import PROGRAM


# ---- scenes ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(TASKS))
def test_random_starts_are_deterministic_valid_and_bounded(name):
    base = get_task(name)
    tasks = [randomize_starts(base, seed) for seed in range(20)]
    assert randomize_starts(base, 7).starts == tasks[7].starts           # same seed, same scene
    assert len({tuple(sorted(t.starts.items())) for t in tasks}) == 20     # seeds differ
    for t in tasks:
        assert starts_valid(t, t.starts)
        for cup, (x, y) in t.starts.items():
            x0, y0 = base.starts[cup]
            assert abs(x - x0) <= 0.05 + 1e-9 and abs(y - y0) <= 0.05 + 1e-9
        assert t.slots == base.slots and t.plan == base.plan and t.extra["start_seed"] >= 0
    assert base.starts == TASKS[name]().starts                            # the original is untouched


def test_rejected_draws_are_resampled_deterministically():
    calls = []

    def every_other(task):
        calls.append(task.extra["start_draws"])
        return len(calls) % 2 == 0

    a = randomize_starts(get_task("pyramid3"), 4, check=every_other)
    calls.clear()
    b = randomize_starts(get_task("pyramid3"), 4, check=every_other)
    assert a.starts == b.starts and a.extra["start_draws"] == 2


def test_seed_parsing():
    assert compare.parse_seeds("0-3,7") == [0, 1, 2, 3, 7]
    for bad in ("", "3,3", "-1"):
        with pytest.raises(ValueError):
            compare.parse_seeds(bad)


# ---- statistics -----------------------------------------------------------------------
def test_wilson_and_exact_tests():
    assert compare.wilson(24, 25) == pytest.approx((0.805, 0.993), abs=2e-3)
    assert compare.wilson(25, 25) == pytest.approx((0.867, 1.0), abs=2e-3)
    assert compare.wilson(0, 0) == (None, None)
    assert compare.binom_two_sided(0, 0) == 1.0
    assert compare.binom_two_sided(0, 6) == pytest.approx(2 / 64, abs=1e-4)
    assert compare.binom_two_sided(3, 6) == 1.0
    lo, hi = compare.bootstrap_median_ci([10, 11, 12, 13, 14] * 4)
    assert 10 <= lo <= 12 <= hi <= 14


def test_decisions_usage_is_kept():
    response = {"id": "r", "usage": {"input_tokens": 120, "output_tokens": 4},
                "answers": [{"name": "next_action", "type": "choice", "choice": "a", "confidence": 0.7,
                             "probabilities": [{"value": "a", "probability": 0.8},
                                               {"value": "b", "probability": 0.2}]}]}
    d = parse_answer(response, {"a": "", "b": ""})
    assert d.usage == {"input_tokens": 120, "output_tokens": 4}


def test_prices_and_break_even():
    tokens = {"input_tokens": 1_000_000, "cached_input_tokens": 400_000, "output_tokens": 100_000,
              "reasoning_tokens": 0}
    prices = {"m": {"input": 1.0, "cached_input": 0.1, "output": 10.0, "per_call": 0.01}}
    assert compare._price(tokens, "m", prices, calls=2) == pytest.approx(0.6 + 0.04 + 1.0 + 0.02)
    assert compare._price(tokens, "other", prices) is None
    assert compare._price(None, "m", prices) is None


# ---- one offline paired sweep ---------------------------------------------------------
class FirstSkill:
    """Deterministic selector: the alphabetically first skill instance, else home, else wait.
    Reports usage so the token path is exercised."""
    __test__ = False

    def __init__(self):
        self.calls = 0

    def next_action(self, observation, options, task_text=None):
        self.calls += 1
        general = {"wait", "release", "raise"}
        keys = sorted(k for k in options if k.split("(")[0] not in general | {"home"}) \
            or sorted(k for k in options if k.startswith("home")) or ["wait"]
        key = keys[0]
        rest = (0.2 / (len(options) - 1)) if len(options) > 1 else 0.0
        probs = {k: (0.8 if len(options) > 1 else 1.0) if k == key else rest for k in options}
        return Decision(key, probs[key], 0.6, probs, 0.25, f"d{self.calls}",
                        {"input_tokens": 300, "output_tokens": 5})


def test_paired_sweep_writes_matched_episodes_and_summary(tmp_path):
    def clients(condition):
        if condition == "skills":
            return {"decisions_client": FirstSkill()}
        return {"llm": ScriptedLLM([{"note": "all", "code": PROGRAM.replace("STOP_HERE", "pass")}])}

    seed = 2
    written = compare.run_sweep("pyramid3", [seed], ("skills", "agent_code"), out_dir=tmp_path,
                                make_clients=clients, verbose=False)
    assert len(written) == 2
    # resuming skips finished episodes
    assert compare.run_sweep("pyramid3", [seed], ("skills", "agent_code"), out_dir=tmp_path,
                             make_clients=clients, verbose=False) == []
    runs = compare.load(tmp_path)
    assert {r["comparison"]["condition"] for r in runs} == {"skills", "agent_code"}
    starts = [r["comparison"]["start_xy"] for r in runs]
    assert starts[0] == starts[1] != {c: list(xy) for c, xy in get_task("pyramid3").starts.items()}
    for run in runs:
        m = run["metrics"]
        assert m["success"], (run["comparison"]["condition"], m["error"])
        assert m["robot_motion_s"] > 5 and m["episode_time_s"] == pytest.approx(
            m["robot_motion_s"] + m["api_time_s"], abs=1e-2)
    skills = next(r for r in runs if r["comparison"]["condition"] == "skills")
    assert skills["metrics"]["tokens"]["input_tokens"] == 300 * skills["metrics"]["calls"]
    assert skills["metrics"]["api_time_s"] == pytest.approx(0.25 * skills["metrics"]["calls"])
    assert skills["authoring"]["library"] == "generated_pyramid3.json"
    assert skills["authoring"]["input_tokens"] > 0

    rows, pairs = compare.summarise(runs)
    assert {r["condition"] for r in rows} == {"skills", "agent_code"}
    assert all(r["n"] == 1 and r["successes"] == 1 for r in rows)
    (pair,) = pairs
    assert pair["paired_seeds"] == 1 and pair["both_succeed"] == 1 and pair["baseline"] == "agent_code/none"
    text = compare.markdown(rows, pairs)
    assert "Paired: skills vs baseline" in text and "One-time skill authoring" in text
    json.dumps({"groups": rows, "paired": pairs}, allow_nan=False)
    assert compare.plot(runs, tmp_path / "fig.png").exists()
