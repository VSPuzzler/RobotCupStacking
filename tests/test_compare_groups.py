"""Grouping and pairing across models/variants/noise, cache-write pricing, and the seeded
observation-noise layer (no simulator, no API)."""
import numpy as np
import pytest

from cupstack import compare
from cupstack.agent_llm import token_counts
from cupstack.skills import World
from cupstack.task import get_task


def _run(condition, seed, *, success=True, api=1.0, model="gpt-6-luna", variant=None, noise=0.0,
         tokens=None):
    variant = variant or ("generated_pyramid3.json" if condition == "skills" else "none")
    return {"comparison": {"task": "pyramid3", "condition": condition, "variant": variant,
                           "model": model, "starts": "random", "seed": seed, "obs_noise": noise},
            "metrics": {"success": success, "error": None, "calls": 2, "api_time_s": api,
                        "call_latencies_s": [api / 2] * 2, "first_call_s": api / 2,
                        "robot_motion_s": 20.0, "episode_time_s": 20.0 + api,
                        "waiting_fraction": api / (20 + api), "tokens": tokens},
            "_file": f"{condition}_{model}_{seed}.json"}


def test_luna_skills_pair_against_sol_and_hinted_baselines_but_not_noisy_skills():
    runs = []
    for seed in range(4):
        runs += [_run("skills", seed, api=0.5),
                 _run("skills", seed, api=0.6, noise=0.005, success=seed != 0),
                 _run("agent_direct", seed, api=5.0),
                 _run("agent_direct", seed, api=20.0, model="gpt-6-sol", success=seed != 1),
                 _run("agent_direct", seed, api=6.0, variant="author")]
    rows, pairs = compare.summarise(runs)
    # Every (condition, variant, model, noise) is its own group.
    assert len(rows) == 5
    assert {(r["condition"], r["variant"], r["model"], r["obs_noise"]) for r in rows} == {
        ("skills", "generated_pyramid3.json", "gpt-6-luna", 0.0),
        ("skills", "generated_pyramid3.json", "gpt-6-luna", 0.005),
        ("agent_direct", "none", "gpt-6-luna", 0.0), ("agent_direct", "none", "gpt-6-sol", 0.0),
        ("agent_direct", "author", "gpt-6-luna", 0.0)}
    # The noisy skills group has no equally noisy baseline here: only noise-free pairs.
    assert len(pairs) == 3 and all(p["obs_noise"] == 0.0 for p in pairs)
    by = {(p["baseline"], p["baseline_model"]): p for p in pairs}
    sol = by[("agent_direct/none", "gpt-6-sol")]
    assert sol["skills_model"] == "gpt-6-luna" and sol["paired_seeds"] == 4
    assert sol["api_time_ratio_median"] == pytest.approx(40.0)
    assert (sol["skills_only"], sol["baseline_only"]) == (1, 0)
    assert by[("agent_direct/author", "gpt-6-luna")]["api_time_ratio_median"] == pytest.approx(12.0)
    assert "baseline model" in compare.markdown(rows, pairs)


def test_cache_writes_are_counted_and_priced():
    usage = {"input_tokens": 2000, "output_tokens": 0,
             "input_tokens_details": {"cached_tokens": 500, "cache_write_tokens": 1000}}
    t = token_counts(usage)
    assert (t["cached_input_tokens"], t["cache_write_tokens"]) == (500, 1000)
    prices = {"m": {"input": 0.10, "cached_input": 0.01, "cache_write": 0.125, "output": 0.5}}
    expected = (500 * 0.10 + 500 * 0.01 + 1000 * 0.125) / 1e6
    assert compare._price(t, "m", prices) == pytest.approx(expected)
    # Records written before cache-write tokens were tracked still price as before.
    old = {"input_tokens": 2000, "cached_input_tokens": 500, "output_tokens": 0, "reasoning_tokens": 0}
    assert compare._price(old, "m", prices) == pytest.approx((1500 * 0.10 + 500 * 0.01) / 1e6)


def test_noise_is_part_of_the_file_name():
    a = compare.episode_path("o", "pyramid3", "skills", "x.json", "gpt-6-luna", "random", 3)
    b = compare.episode_path("o", "pyramid3", "skills", "x.json", "gpt-6-luna", "random", 3, 0.005)
    assert a.name == "skills__x__gpt-6-luna__random__s3.json"
    assert b.name == "skills__x__gpt-6-luna__random__noise5mm__s3.json"


class _Pose:
    def __init__(self, p):
        self._p = np.array(p, float)

    def translation(self):
        return self._p.copy()


class _Stub:
    """Just enough of Primitives/DualArmSim for World's geometry."""
    def __init__(self, task):
        self.sim = self
        self.ik = self
        self.task = task

    def fk(self, arm, q):
        return _Pose([0.3, -0.2 if arm == "left" else 0.2, 0.3])

    def cup_pose(self, cup):
        x, y = self.task.starts[cup]
        return _Pose([x, y, self.task.cups[cup].height / 2])


def test_observation_noise_is_off_by_default_seeded_and_redrawn_per_observation():
    task = get_task("pyramid3")
    stub = _Stub(task)
    clean = World(task, stub)
    clean.resample_noise()
    for cup, (x, y) in task.starts.items():
        assert clean.cup_xyz(cup)[:2] == pytest.approx([x, y], abs=0)

    def draws(seed, n=3):
        w = World(task, stub, obs_noise=0.005, noise_seed=seed)
        out = []
        for _ in range(n):
            w.resample_noise()
            out.append(np.array([w.cup_xyz(c) for c in task.cups]))
        return out

    a, b, c = draws(7), draws(7), draws(8)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))           # same seed, same stream
    assert not np.array_equal(a[0], c[0])                           # different seed differs
    assert not np.array_equal(a[0], a[1])                           # redrawn each observation
    true = np.array([stub.cup_pose(c).translation() for c in task.cups])
    err = np.concatenate([x - true for x in draws(1, 200)])
    assert np.all(err[:, 2] == 0)                                   # z untouched unless asked
    assert np.std(err[:, :2]) == pytest.approx(0.005, rel=0.1)
    with pytest.raises(ValueError):
        World(task, stub, obs_noise=-1)


class _Refuses:
    """A Decisions client that must never be called with fewer than two options."""
    def next_action(self, observation, options, task_text=None):
        assert len(options) >= 2, options
        from cupstack.decisions import Decision
        key = sorted(options)[0]
        return Decision(key, 0.9, 0.9, {k: 0.9 if k == key else 0.1 / (len(options) - 1) for k in options},
                        0.1, "d", {"input_tokens": 10, "output_tokens": 0})


def test_single_option_steps_skip_the_model_and_are_not_counted_as_calls(monkeypatch):
    """With only `wait` feasible the policy waits without a model call (the API rejects a
    one-choice question), and the idle check then ends the episode."""
    from cupstack import skill_stack, skills
    from cupstack.skills import Instance
    from cupstack.task import get_task
    monkeypatch.setattr(skill_stack, "ground", lambda library, world: {
        "wait": Instance("wait", "general", "wait", {}, "Hold 0.1 s.")})
    out = skill_stack.run(_Refuses(), skills.HANDWRITTEN, get_task("pyramid3", gripper="pad"),
                          verbose=False, max_decisions=10)
    assert not out["success"] and "only wait" in out["error"]
    assert out["decision_log"] and all(r.get("forced") for r in out["decision_log"])
    m = compare.episode_metrics(out, get_task("pyramid3"))
    assert m["calls"] == 0 and m["api_time_s"] == 0
    from cupstack import confidence
    assert confidence.records(out) == []


def test_noisy_groups_pair_only_at_the_same_noise_level():
    runs = []
    for seed in range(3):
        runs += [_run("skills", seed, api=0.5), _run("agent_direct", seed, api=5.0),
                 _run("skills", seed, api=0.6, noise=0.01, success=seed != 0),
                 _run("agent_direct", seed, api=9.0, noise=0.01, success=seed == 0),
                 _run("agent_direct", seed, api=7.0, noise=0.005)]
    rows, pairs = compare.summarise(runs)
    by = {p["obs_noise"]: p for p in pairs}
    assert sorted(by) == [0.0, 0.01]                                # 5 mm baseline has no skills partner
    assert by[0.01]["api_time_ratio_median"] == pytest.approx(15.0)
    assert (by[0.01]["skills_only"], by[0.01]["baseline_only"]) == (2, 1)
    assert by[0.0]["api_time_ratio_median"] == pytest.approx(10.0)
