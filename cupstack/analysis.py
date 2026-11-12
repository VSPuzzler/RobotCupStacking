"""Aggregate experiment results: per-condition table, calibration of p_choice / API confidence.

    python -m cupstack.analysis --dirs results/exp_gpt6luna:gpt-6-luna results/exp_heuristic:heuristic \
        --scripted results/exp_scripted --out results/summary.md --fig results/figures
"""
import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

CRITICAL = ("close_gripper", "lower_to_place", "release")   # decisions whose outcome is checkable
CLIP_MM = 250.0                                            # cap on per-cup error used in means


def load(d):
    runs = []
    for f in sorted(Path(d).glob("*.json")):
        r = json.load(open(f))
        j = f.with_suffix(".jsonl")
        r["decisions"] = [json.loads(line) for line in open(j)] if j.exists() else []
        runs.append(r)
    return runs


def auroc(scores, labels):
    """Probability a random positive outranks a random negative (ties = 0.5); None if one class."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def brier(scores, labels):
    return float(np.mean([(s - y) ** 2 for s, y in zip(scores, labels)])) if scores else None


def decision_outcome(rec):
    """Ground-truth outcome of a critical decision, or None if not applicable."""
    t = rec["truth_after"]
    if rec["chosen"] == "close_gripper":
        return bool(t["held"])
    if rec["chosen"] == "lower_to_place":
        return bool(t["cup_to_target_mm"] < 12)          # cup within 12 mm of slot after lowering
    if rec["chosen"] == "release":
        return bool(t["cup_to_target_mm"] < 20)          # cup within the 2 cm tolerance after release
    return None


def per_condition(runs):
    by = defaultdict(list)
    for r in runs:
        by[r["condition"]].append(r)
    rows = {}
    for c, rs in by.items():
        n = len(rs)
        clip = lambda e: min(e * 1000, CLIP_MM)          # a cup flung across the room would dominate means
        err = [clip(e["error_m"]) for r in rs for e in r["cups"].values()]
        top = [clip(r["cups"]["cup_top"]["error_m"]) for r in rs]
        ejected = sum(any(e["error_m"] > 1.0 for e in r["cups"].values()) for r in rs)
        rows[c] = dict(
            n=n, ejected=ejected, success=sum(r["success"] for r in rs), collapsed=sum(r.get("collapsed", False) for r in rs),
            decisions=statistics.mean(r["n_decisions"] for r in rs),
            tokens=statistics.mean(r.get("api_tokens", {}).get("input", 0) for r in rs),
            sim_time=statistics.mean(r["sim_time_s"] for r in rs),
            mean_err_mm=statistics.mean(err), top_err_mm=statistics.mean(top),
            prim_fail=statistics.mean(r.get("primitive_failures", 0) for r in rs),
            lat_med=(statistics.median([r["latency_s"]["median"] for r in rs if "latency_s" in r])
                     if any("latency_s" in r for r in rs) else None),
            lat_p95=(max(r["latency_s"]["p95"] for r in rs if "latency_s" in r)
                     if any("latency_s" in r for r in rs) else None))
    return rows


def calibration(runs):
    """Pooled over all real-model decisions; returns dict of tables."""
    recs = [d for r in runs for d in r["decisions"] if d.get("p_choice") is not None]
    out = {"n_decisions": len(recs)}
    for name, key in (("p_choice", "p_choice"), ("api_confidence", "api_confidence")):
        ok_all = [bool(d["primitive_ok"]) for d in recs if d.get(key) is not None]
        crit = [(d[key], decision_outcome(d)) for d in recs if d.get(key) is not None
                and d["chosen"] in CRITICAL and decision_outcome(d) is not None]
        sc, yc = [c[0] for c in crit], [c[1] for c in crit]
        bins = []
        for lo, hi in ((0, 0.6), (0.6, 0.9), (0.9, 1.01)):
            sel = [(s, y) for s, y in crit if lo <= s < hi]
            bins.append({"range": f"[{lo:.1f},{min(hi, 1):.1f})", "n": len(sel),
                         "success_rate": (sum(y for _, y in sel) / len(sel)) if sel else None,
                         "mean_conf": (statistics.mean(s for s, _ in sel) if sel else None)})
        out[name] = {"primitive_ok_rate": float(np.mean(ok_all)) if ok_all else None,
                     "critical_n": len(crit), "critical_success_rate": float(np.mean(yc)) if yc else None,
                     "critical_auroc": auroc(sc, yc), "critical_brier": brier(sc, [float(y) for y in yc]),
                     "bins": bins}
    # sub-task level: min p_choice over the sub-task vs. final placement success
    st_s, st_y, st_a = [], [], []
    for r in runs:
        by = defaultdict(list)
        for d in r["decisions"]:
            if d.get("p_choice") is not None:
                by[d["subtask"]].append(d)
        for sub, ds in by.items():
            cup = sub.split(":")[1]
            st_s.append(min(d["p_choice"] for d in ds))
            st_a.append(min(d["api_confidence"] for d in ds if d.get("api_confidence") is not None) if any(
                d.get("api_confidence") is not None for d in ds) else None)
            st_y.append(r["cups"][cup]["error_m"] < 0.02)
    out["subtask"] = {"n": len(st_y), "success_rate": float(np.mean(st_y)) if st_y else None,
                      "auroc_min_p_choice": auroc(st_s, st_y)}
    return out


# ---- statistics (no scipy) ------------------------------------------------------------------
def wilson(k, n, z=1.96):
    """95% Wilson score interval for a binomial proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from discordant counts (b: A-only successes, c: B-only)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)


def paired_table(runs, conds):
    """Pairwise paired comparisons of success across seeds (same seed = same layout + noise draw)."""
    succ = defaultdict(dict)
    for r in runs:
        succ[r["condition"]][r["seed"]] = bool(r["success"])
    out = "| A vs B | seeds | A only | B only | exact McNemar p | decisions A / B (mean) |\n|---|---|---|---|---|---|\n"
    dec = defaultdict(dict)
    for r in runs:
        dec[r["condition"]][r["seed"]] = r["n_decisions"]
    for i, x in enumerate(conds):
        for y in conds[i + 1:]:
            if x not in succ or y not in succ:
                continue
            seeds = sorted(set(succ[x]) & set(succ[y]))
            b = sum(succ[x][s] and not succ[y][s] for s in seeds)
            c = sum(succ[y][s] and not succ[x][s] for s in seeds)
            da = statistics.mean(dec[x][s] for s in seeds)
            db = statistics.mean(dec[y][s] for s in seeds)
            out += f"| {x} vs {y} | {len(seeds)} | {b} | {c} | {mcnemar_exact(b, c):.3f} | {da:.1f} / {db:.1f} |\n"
    return out


def auroc_ci(runs, key, n_boot=1000, seed=0):
    """Cluster bootstrap (resample whole runs) 95% CI for critical-decision AUROC."""
    rng = np.random.default_rng(seed)
    per_run = []
    for r in runs:
        pts = [(d[key], decision_outcome(d)) for d in r["decisions"]
               if d.get(key) is not None and d["chosen"] in CRITICAL and decision_outcome(d) is not None]
        per_run.append(pts)
    vals = []
    for _ in range(n_boot):
        pts = [p for i in rng.integers(0, len(per_run), len(per_run)) for p in per_run[i]]
        v = auroc([s for s, _ in pts], [y for _, y in pts])
        if v is not None:
            vals.append(v)
    return (float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))) if vals else (None, None)


def sensitivity_table(runs, order):
    """Success among runs where no cup was ejected (> 1 m from its slot): a simulator artifact."""
    by = defaultdict(list)
    for r in runs:
        by[r["condition"]].append(r)
    h = "| condition | all runs | runs with an ejected cup | success excluding ejected runs |\n|---|---|---|---|\n"
    for c in order:
        if c in by:
            rs = by[c]
            keep = [r for r in rs if not any(e["error_m"] > 1.0 for e in r["cups"].values())]
            k = sum(r["success"] for r in keep)
            h += f"| {c} | {sum(r['success'] for r in rs)}/{len(rs)} | {len(rs) - len(keep)} | {k}/{len(keep)} = {k / max(len(keep), 1):.0%} |\n"
    return h


def success_ci_table(rows, order):
    h = "| condition | success | 95% Wilson CI |\n|---|---|---|\n"
    for c in order:
        if c in rows:
            k, n = rows[c]["success"], rows[c]["n"]
            lo, hi = wilson(k, n)
            h += f"| {c} | {k}/{n} = {k / n:.0%} | [{lo:.0%}, {hi:.0%}] |\n"
    return h


def fmt(v, nd=1):
    return "–" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def table(rows, order):
    h = ("| condition | runs | success | collapsed | decisions | input tok/run | mean err (mm, clipped 250) | top-cup err (mm, clipped 250) "
         "| prim. fails | sim time (s) | lat med / p95 (s) | ejected cups |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    for c in order:
        if c in rows:
            r = rows[c]
            lat = "–" if r["lat_med"] is None else f"{r['lat_med']:.2f} / {r['lat_p95']:.2f}"
            h += (f"| {c} | {r['n']} | {r['success']}/{r['n']} | {r['collapsed']} | {fmt(r['decisions'])} | "
                  f"{fmt(r['tokens'], 0)} | {fmt(r['mean_err_mm'])} | {fmt(r['top_err_mm'])} | "
                  f"{fmt(r['prim_fail'])} | {fmt(r['sim_time'])} | {lat} | {r['ejected']} |\n")
    return h


def make_figures(groups, figdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Path(figdir).mkdir(parents=True, exist_ok=True)
    order = ["open_loop", "coarse", "matched", "fixed", "conf", "conf_corr"]
    for label, rows in groups.items():
        cs = [c for c in order if c in rows]
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
        ps = [rows[c]["success"] / rows[c]["n"] for c in cs]
        cis = [wilson(rows[c]["success"], rows[c]["n"]) for c in cs]
        ax[0].bar(cs, ps, color="#4c78a8",
                  yerr=[[p - lo for p, (lo, _) in zip(ps, cis)], [hi - p for p, (_, hi) in zip(ps, cis)]],
                  capsize=3, ecolor="#333")
        ax[0].set_ylim(0, 1.05); ax[0].set_title("Success rate (95% Wilson CI)")
        ax[1].bar(cs, [rows[c]["top_err_mm"] for c in cs], color="#f58518")
        ax[1].set_title("Top-cup placement error (mm)")
        ax[2].bar(cs, [rows[c]["decisions"] for c in cs], color="#54a24b")
        ax[2].set_title("Decisions per run")
        for a in ax:
            a.tick_params(axis="x", rotation=30)
        fig.suptitle(label); fig.tight_layout()
        fig.savefig(Path(figdir) / f"conditions_{label.replace(' ', '_')}.png", dpi=130)
        plt.close(fig)


def make_calibration_figure(cal, figdir, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Path(figdir).mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for a_, key, title in zip(ax, ("p_choice", "api_confidence"), ("chosen-option probability", "API confidence score")):
        bins = [b for b in cal[key]["bins"] if b["n"]]
        xs = [b["mean_conf"] for b in bins]
        ys = [b["success_rate"] for b in bins]
        cis = [wilson(round(b["success_rate"] * b["n"]), b["n"]) for b in bins]
        a_.errorbar(xs, ys, yerr=[[y - lo for y, (lo, _) in zip(ys, cis)], [hi - y for y, (_, hi) in zip(ys, cis)]],
                    fmt="o-", color="#4c78a8", capsize=3)
        a_.plot([0, 1], [0, 1], "--", color="#999", label="perfect calibration")
        for x, y, b in zip(xs, ys, bins):
            a_.annotate(f"n={b['n']}", (x, y), textcoords="offset points", xytext=(6, -12), fontsize=8)
        a_.set_xlim(0, 1); a_.set_ylim(0, 1.05); a_.set_xlabel(title)
    ax[0].set_ylabel("physical success of critical decision"); ax[0].legend(fontsize=8)
    fig.suptitle(f"Reliability ({label}; grasp / lower-onto-slot / release decisions)"); fig.tight_layout()
    fig.savefig(Path(figdir) / f"calibration_{label.replace(' ', '_')}.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True, help="dir:label")
    ap.add_argument("--scripted", nargs="*", default=[], help="dirs of scripted open-loop results")
    ap.add_argument("--out", default="results/summary.md")
    ap.add_argument("--fig", default="results/figures")
    a = ap.parse_args()
    order = ["open_loop", "coarse", "matched", "fixed", "conf", "conf_corr"]
    md, groups = ["# Experiment summary\n"], {}
    scripted = [r for d in a.scripted for r in load(d)]
    for spec in a.dirs:
        d, label = spec.split(":")
        runs = load(d)
        rows = per_condition(runs + scripted)
        groups[label] = rows
        md.append(f"## {label}  ({len(runs)} closed-loop runs from `{d}`)\n\n" + table(rows, order))
        md.append("\n### Success with 95% Wilson intervals\n\n" + success_ci_table(rows, order))
        md.append("\n### Sensitivity: excluding runs with an ejected cup (simulator artifact)\n\n"
                  + sensitivity_table(runs, order))
        md.append("\n### Paired comparisons (same seed = same layout and noise draw)\n\n"
                  + paired_table(runs + scripted, [c for c in order if c in rows]))
        cal = calibration(runs)
        if cal["n_decisions"]:
            for k in ("p_choice", "api_confidence"):
                lo, hi = auroc_ci(runs, k)
                cal[k]["critical_auroc_ci95"] = [lo, hi]
            make_calibration_figure(cal, a.fig, label)
            md.append(f"\n### Calibration ({cal['n_decisions']} decisions)\n\n```json\n"
                      + json.dumps(cal, indent=1) + "\n```\n")
    make_figures(groups, a.fig)
    Path(a.out).write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
