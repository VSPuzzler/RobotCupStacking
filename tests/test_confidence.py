"""Confidence analysis: AUROC, cluster bootstrap, reliability bins, meaningfulness flag."""
import json

import numpy as np
import pytest

from cupstack import confidence as cf


def test_auroc_matches_definition():
    assert cf.auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert cf.auroc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == 0.0
    assert cf.auroc([0.5, 0.5], [1, 0]) == 0.5                 # ties count half
    assert cf.auroc([0.9, 0.3, 0.6], [1, 0, 0]) == 1.0
    assert cf.auroc([0.9, 0.3, 0.6], [1, 1, 0]) == 0.5
    assert cf.auroc([0.9, 0.8], [1, 1]) is None                # one class only


def test_reliability_bins_and_ece():
    bins, ece = cf.reliability([0.05, 0.05, 0.95, 0.95], [0, 0, 1, 1])
    assert len(bins) == 10 and bins[0]["n"] == 2 and bins[9]["n"] == 2
    assert bins[0]["success_rate"] == 0 and bins[9]["success_rate"] == 1
    assert ece == pytest.approx(0.05)
    assert cf.reliability([1.0], [1])[0][9]["n"] == 1          # p = 1 lands in the top bin


def _run(success, decisions, noise=0.0):
    log = [{"p_choice": p, "api_confidence": c, "result": {"ok": ok}, "kind": "primitive"}
           for p, c, ok in decisions]
    log.append({"error": "api failure row without an action"})
    return {"comparison": {"obs_noise": noise}, "metrics": {"success": success}, "decision_log": log}


def test_analysis_separates_and_flags_small_samples():
    rng = np.random.default_rng(0)
    runs = []
    for i in range(30):
        bad = i % 3 == 0                                       # 10 failed episodes
        ds = [(float(rng.uniform(0.85, 1.0)), 0.9, True) for _ in range(3)]
        if bad:
            ds.append((float(rng.uniform(0.3, 0.6)), 0.4, False))
        runs.append(_run(not bad, ds))
    r = cf.analyse(runs)
    assert r["episodes"] == 30 and r["episode_failures"] == 10 and r["action_failures"] == 10
    assert r["decisions"] == 100                               # the error rows are skipped
    assert r["action_auroc_p_choice"] == 1.0
    lo, hi = r["action_auroc_p_choice_ci95"]
    assert lo == hi == 1.0
    assert r["episode_auroc_min_p_choice"] == 1.0
    assert r["mean_p_choice_failed_episodes"] < r["mean_p_choice_successful_episodes"]
    assert r["action_level_meaningful"] and r["episode_level_meaningful"]

    few = cf.analyse(runs[:6])                                 # 2 failures
    assert not few["action_level_meaningful"] and not few["episode_level_meaningful"]
    allok = cf.analyse([_run(True, [(0.9, 0.9, True)]) for _ in range(5)])
    assert allok["action_auroc_p_choice"] is None and allok["action_auroc_p_choice_ci95"] == (None, None)
    assert "no (< 5 failures)" in cf.markdown({0.0: allok})


def test_groups_by_noise_and_writes_outputs(tmp_path):
    runs = [_run(True, [(0.9, 0.8, True)], 0.0), _run(False, [(0.4, 0.3, False)], 0.005),
            _run(True, [(0.8, 0.7, True)], 0.005)]
    groups = cf.by_noise(runs)
    assert list(groups) == [0.0, 0.005] and len(groups[0.005]) == 2
    results = {k: cf.analyse(v) for k, v in groups.items()}
    assert cf.plot_reliability(results, tmp_path / "rel.png").exists()
    json.dumps({str(k): v for k, v in results.items()})
