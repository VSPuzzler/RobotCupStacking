"""Does the Decisions model's confidence predict failure? (Decisions-policy runs)

Two scores are logged at every decision: `p_choice` (the probability the model put on the
option it chose) and `api_confidence` (the API's separate confidence field). For each we ask:

* action level   -- does the score predict whether the chosen action executes successfully?
* episode level  -- does the episode's mean (or minimum) score predict task failure?

Reported: AUROC (score higher -> success), with a 95% bootstrap CI that resamples whole
episodes (decisions within an episode are not independent); a 10-bin reliability diagram of
p_choice against action success, with the expected calibration error; and the mean p_choice
of successful vs failed episodes. With fewer than MIN_FAILURES failures the numbers are
written but flagged as not meaningful.

    python -m cupstack.confidence --task pyramid3
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .compare import OUT as COMPARISON

OUT = Path("results/confidence")
MIN_FAILURES = 5
SCORES = ("p_choice", "api_confidence")


def load_decisions(out_dir=COMPARISON, task="pyramid3"):
    runs = []
    for path in sorted(Path(out_dir).glob(f"{task}/decisions__*__s*.json")):
        run = json.loads(path.read_text())
        if "comparison" in run:
            run["_file"] = str(path)
            runs.append(run)
    return runs


def records(run):
    """One row per executed decision: scores, whether the action executed, episode outcome."""
    rows = []
    for r in run.get("decision_log", []):
        if "p_choice" not in r or "result" not in r or r.get("forced"):
            continue                                  # API error rows / no-choice steps carry no score
        rows.append({"p_choice": float(r["p_choice"]), "api_confidence": float(r["api_confidence"]),
                     "action_ok": bool(r["result"]["ok"]), "kind": r.get("kind")})
    return rows


def auroc(scores, labels):
    """P(score of a random positive > score of a random negative), ties counted half.
    labels: 1 = success. None if either class is empty."""
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return None
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / diff.size)


def cluster_bootstrap_auroc(groups, reps=2000, seed=0):
    """groups: list of (scores, labels) per episode. Resamples episodes with replacement."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        pick = rng.integers(0, len(groups), len(groups))
        s = np.concatenate([groups[i][0] for i in pick]) if len(pick) else np.array([])
        y = np.concatenate([groups[i][1] for i in pick]) if len(pick) else np.array([])
        a = auroc(s, y)
        if a is not None:
            vals.append(a)
    if len(vals) < reps * 0.5:                        # most resamples lacked one class
        return (None, None)
    return tuple(round(float(v), 3) for v in np.quantile(vals, [0.025, 0.975]))


def reliability(scores, labels, bins=10):
    """Equal-width bins on [0, 1]: count, mean score and observed success rate per bin, + ECE."""
    s, y = np.asarray(scores, float), np.asarray(labels, float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(s, edges[1:-1], right=True), 0, bins - 1)
    out, ece = [], 0.0
    for b in range(bins):
        m = idx == b
        n = int(m.sum())
        row = {"bin": [round(edges[b], 2), round(edges[b + 1], 2)], "n": n,
               "mean_score": round(float(s[m].mean()), 4) if n else None,
               "success_rate": round(float(y[m].mean()), 4) if n else None}
        if n:
            ece += n / len(s) * abs(float(s[m].mean()) - float(y[m].mean()))
        out.append(row)
    return out, (round(ece, 4) if len(s) else None)


def analyse(runs):
    """Results for one group of Decisions-policy runs (e.g. one noise level)."""
    per_ep = [(run, records(run)) for run in runs]
    per_ep = [(run, rows) for run, rows in per_ep if rows]
    actions = [r for _, rows in per_ep for r in rows]
    ep_ok = [bool(run["metrics"]["success"]) for run, _ in per_ep]
    n_action_fail = sum(not r["action_ok"] for r in actions)
    n_ep_fail = sum(not ok for ok in ep_ok)
    out = {"episodes": len(per_ep), "episode_failures": n_ep_fail,
           "decisions": len(actions), "action_failures": n_action_fail}
    for score in SCORES:
        groups = [(np.array([r[score] for r in rows]), np.array([r["action_ok"] for r in rows]))
                  for _, rows in per_ep]
        s = np.concatenate([g[0] for g in groups]) if groups else np.array([])
        y = np.concatenate([g[1] for g in groups]) if groups else np.array([])
        a = auroc(s, y)
        out[f"action_auroc_{score}"] = None if a is None else round(a, 3)
        out[f"action_auroc_{score}_ci95"] = cluster_bootstrap_auroc(groups) if a is not None else (None, None)
        mean_s = [float(np.mean([r[score] for r in rows])) for _, rows in per_ep]
        min_s = [float(np.min([r[score] for r in rows])) for _, rows in per_ep]
        for name, vals in (("mean", mean_s), ("min", min_s)):
            a = auroc(vals, ep_ok)
            out[f"episode_auroc_{name}_{score}"] = None if a is None else round(a, 3)
            out[f"episode_auroc_{name}_{score}_ci95"] = _bootstrap_episode_auroc(vals, ep_ok) \
                if a is not None else (None, None)
        ok_vals = [v for v, ok in zip(mean_s, ep_ok) if ok]
        bad_vals = [v for v, ok in zip(mean_s, ep_ok) if not ok]
        out[f"mean_{score}_successful_episodes"] = round(float(np.mean(ok_vals)), 4) if ok_vals else None
        out[f"mean_{score}_failed_episodes"] = round(float(np.mean(bad_vals)), 4) if bad_vals else None
    bins, ece = reliability([r["p_choice"] for r in actions], [r["action_ok"] for r in actions])
    out["reliability_p_choice"] = bins
    out["ece_p_choice"] = ece
    out["action_level_meaningful"] = n_action_fail >= MIN_FAILURES
    out["episode_level_meaningful"] = n_ep_fail >= MIN_FAILURES
    return out


def _bootstrap_episode_auroc(scores, labels, reps=2000, seed=0):
    groups = [(np.array([s]), np.array([y])) for s, y in zip(scores, labels)]
    return cluster_bootstrap_auroc(groups, reps, seed)


def by_noise(runs):
    groups = {}
    for run in runs:
        groups.setdefault(float(run["comparison"].get("obs_noise", 0.0)), []).append(run)
    return dict(sorted(groups.items()))


def markdown(results):
    lines = ["| obs noise (m) | episodes | episode failures | decisions | action failures | "
             "action AUROC p_choice [95% CI] | action AUROC api_conf [95% CI] | "
             "episode AUROC mean p_choice [95% CI] | mean p_choice ok / failed eps | ECE p_choice | meaningful? |",
             "|" + "---|" * 11]
    f = lambda v: "n/a" if v is None else v
    ci = lambda v: "[" + ", ".join(str(f(x)) for x in v) + "]"
    for noise, r in results.items():
        meaningful = "yes" if r["action_level_meaningful"] or r["episode_level_meaningful"] else \
            f"no (< {MIN_FAILURES} failures)"
        lines.append(
            f"| {noise:g} | {r['episodes']} | {r['episode_failures']} | {r['decisions']} | {r['action_failures']} | "
            f"{f(r['action_auroc_p_choice'])} {ci(r['action_auroc_p_choice_ci95'])} | "
            f"{f(r['action_auroc_api_confidence'])} {ci(r['action_auroc_api_confidence_ci95'])} | "
            f"{f(r['episode_auroc_mean_p_choice'])} {ci(r['episode_auroc_mean_p_choice_ci95'])} | "
            f"{f(r['mean_p_choice_successful_episodes'])} / {f(r['mean_p_choice_failed_episodes'])} | "
            f"{f(r['ece_p_choice'])} | {meaningful} |")
    return "\n".join(lines) + "\n"


def plot_reliability(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 4.6), constrained_layout=True)
    ax.plot([0, 1], [0, 1], color="#999999", linewidth=1, linestyle="--", label="perfect calibration")
    colors = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
    items = list(zip(results.items(), colors))
    for k, ((noise, r), c) in enumerate(items):
        top = len(items) - k                     # noise-free drawn on top: its bins overlap the rest
        pts = [(b["mean_score"], b["success_rate"], b["n"]) for b in r["reliability_p_choice"] if b["n"]]
        if not pts:
            continue
        x, y, n = map(np.array, zip(*pts))
        ax.plot(x, y, color=c, linewidth=1.5, marker="o", markersize=0, zorder=2 * top)
        ax.scatter(x, y, s=(20 + 6 * np.sqrt(n)) * (1 + 0.6 * k), color=c, edgecolor="white",
                   linewidth=1.5, zorder=2 * top + 1,
                   label=f"noise {noise * 1000:g} mm (ECE {r['ece_p_choice']})")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("p_choice (bin mean)")
    ax.set_ylabel("fraction of actions that executed")
    ax.set_title("Reliability of p_choice, Decisions policy (marker area ~ decisions)", fontsize=9, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e5e5e5", linewidth=0.8)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="pyramid3")
    ap.add_argument("--in-dir", default=str(COMPARISON))
    ap.add_argument("--out-dir", default=str(OUT))
    args = ap.parse_args()
    runs = [r for r in load_decisions(args.in_dir, args.task) if r["comparison"]["model"] == "gpt-6-luna"]
    results = {noise: analyse(group) for noise, group in by_noise(runs).items()}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.task}.json").write_text(json.dumps(
        {str(k): v for k, v in results.items()}, indent=2) + "\n")
    text = markdown(results)
    (out / f"{args.task}.md").write_text(text)
    plot_reliability(results, out / f"{args.task}_reliability.png")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
