"""Analysis of the extension experiments -> results/extensions.md

  multimodal (results/ext_image)    vs text-only coarse   on the same seeds
  disturbance (results/ext_disturb) vs undisturbed coarse on the same seeds
  arm assignment (results/ext_assign) vs fixed-assignment coarse on the same seeds
  six-cup pyramid (results/ext_six) vs rule-based baseline (results/ext_six_heuristic) if present
"""
import statistics
from pathlib import Path

from .analysis import load, mcnemar_exact, wilson

BASE = "results/exp_gpt6luna"


def _coarse(base=BASE):
    return {r["seed"]: r for r in load(base) if r["condition"] == "coarse"}


def _pair(ext, label_a, label_b):
    """Paired comparison on common seeds; ext = list of runs, returns markdown + dict."""
    base = _coarse()
    pairs = [(r, base[r["seed"]]) for r in sorted(ext, key=lambda r: r["seed"]) if r["seed"] in base]
    n = len(pairs)
    ka = sum(a["success"] for a, _ in pairs)
    kb = sum(b["success"] for _, b in pairs)
    only_a = sum(a["success"] and not b["success"] for a, b in pairs)
    only_b = sum(b["success"] and not a["success"] for a, b in pairs)
    A = [a for a, _ in pairs]
    B = [b for _, b in pairs]

    def stats(rs):
        calls = sum(r["api_tokens"]["calls"] for r in rs)
        return dict(dec=statistics.mean(r["n_decisions"] for r in rs),
                    tok_call=sum(r["api_tokens"]["input"] for r in rs) / max(calls, 1),
                    lat=statistics.median(r["latency_s"]["median"] for r in rs),
                    p95=statistics.mean(r["latency_s"]["p95"] for r in rs),
                    cups=statistics.mean(r["n_cups_ok"] for r in rs if "n_cups_ok" in r) if any("n_cups_ok" in r for r in rs) else float("nan"))
    sa, sb = stats(A), stats(B)
    row = lambda lab, k, s: (f"| {lab} | {k}/{n} = {k / n:.0%} | [{wilson(k, n)[0]:.0%}, {wilson(k, n)[1]:.0%}] | {s['dec']:.1f} | "
                             f"{s['tok_call']:.0f} | {s['lat']:.3f} / {s['p95']:.3f} |\n")
    md = ("| condition | success | 95% Wilson | decisions/run | input tok/call | latency med / p95 (s) |\n|---|---|---|---|---|---|\n"
          + row(label_a, ka, sa) + row(label_b, kb, sb)
          + f"\nPaired on {n} seeds: {label_a}-only successes {only_a}, {label_b}-only {only_b}, exact McNemar p = {mcnemar_exact(only_a, only_b):.3f}.\n")
    return md, pairs


def section_image():
    runs = load("results/ext_image")
    if not runs:
        return ""
    md, _ = _pair(runs, "text + image", "text only")
    return "## Multimodal: text-only vs text + rendered image\n\n" + md


def section_disturb():
    runs = load("results/ext_disturb")
    if not runs:
        return ""
    md, _ = _pair(runs, "disturbed (each cup shifted 4 cm once)", "undisturbed")
    ev = [(r, d) for r in runs for d in r["disturbances"]]
    rec = sum(not any(f.endswith(":" + d["cup"]) or (":" + d["cup"] + " ") in f for f in r["failed_subtasks"]) for r, d in ev)
    extra = (f"\nDisturbance events: {len(ev)} (up to 3 per run). Sub-task completed after its cup was shifted: "
             f"{rec}/{len(ev)} = {rec / max(len(ev), 1):.0%}.\n")
    return "## Disturbance recovery (ungrasped cup shifted 4 cm after the first approach)\n\n" + md + extra


def section_assign():
    runs = load("results/ext_assign")
    if not runs:
        return ""
    md, _ = _pair(runs, "model chooses arm+cup", "fixed assignment")
    allasg = [a for r in runs for a in r["assignments"]]
    asg = [a for a in allasg if not a.get("forced")]            # real choices among >= 2 feasible options
    forced = len(allasg) - len(asg)
    same_arm = sum(a["arm"] == a["default_arm"] for a in asg)
    first = [r["assignments"][0] for r in runs if r["assignments"]]
    lat = sorted(a["latency_s"] for a in asg) or [float("nan")]
    extra = (f"\nAssignment steps: {len(allasg)} ({forced} forced because only one arm could reach, no API call; {len(asg)} real choices). "
             f"Among real choices: chose the default arm for the cup {same_arm}/{max(len(asg), 1)} = {same_arm / max(len(asg), 1):.0%}; "
             f"median p_choice {statistics.median(a['p_choice'] for a in asg) if asg else float('nan'):.2f}; "
             f"median candidates offered {statistics.median(a['n_candidates'] for a in asg) if asg else float('nan'):.0f}; "
             f"call latency median {lat[len(lat) // 2]:.3f} s. "
             f"Order is free: first cup picked was not the default first cup in {sum(a['cup'] != 'cup_left' for a in first)}/{len(first)} runs.\n")
    return "## Model-selected arm assignment\n\n" + md + extra


def section_six():
    runs = load("results/ext_six")
    if not runs:
        return ""
    n = len(runs)
    k = sum(r["success"] for r in runs)
    cups = [r["n_cups_ok"] for r in runs]
    md = ("## Six-cup (3-2-1) pyramid\n\n"
          f"Real model, noise k = 0.03, coarse policy, {n} layouts (seeds {sorted(r['seed'] for r in runs)}): "
          f"full success {k}/{n} = {k / n:.0%} (Wilson [{wilson(k, n)[0]:.0%}, {wilson(k, n)[1]:.0%}]); "
          f"cups within 2 cm: mean {statistics.mean(cups):.1f}/6 (distribution {sorted(cups)}); "
          f"decisions/run {statistics.mean(r['n_decisions'] for r in runs):.1f}; input tokens/run "
          f"{statistics.mean(r['api_tokens']['input'] for r in runs):.0f}; latency median "
          f"{statistics.median(r['latency_s']['median'] for r in runs):.3f} s.\n")
    hr = load("results/ext_six_heuristic")
    if hr:
        kh = sum(r["success"] for r in hr)
        md += (f"\nRule-based closed loop, same layouts and noise ({len(hr)} runs): success {kh}/{len(hr)}; "
               f"cups ok mean {statistics.mean(r['n_cups_ok'] for r in hr):.1f}/6.\n")
    return md


def main():
    parts = ["# Extension experiments\n", section_image(), section_disturb(), section_assign(), section_six()]
    text = "\n".join(p for p in parts if p)
    Path("results/extensions.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
