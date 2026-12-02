"""Paired comparison: hierarchical skills policy vs agent-only baselines, same model, same scenes.

Every condition runs on the same seeded start configurations (`task.randomize_starts`), and
the per-step model is the same everywhere (`gpt-6-luna` by default):

  skills         LLM-authored skill library + Decisions API selection (skill_stack)
  agent_direct   the agent sends raw robot commands, called again after each batch
  agent_code     the agent writes a Python program against the raw commands

Trials are interleaved (seed 0: every condition, then seed 1, ...) so API load and latency
drift over a session hit all conditions alike. Finished episodes are skipped, so an
interrupted sweep resumes where it stopped.

    python -m cupstack.compare preflight                           # one tiny call per endpoint
    python -m cupstack.compare seeds --task pyramid3 --seeds 0-24  # list the scenes; no API
    python -m cupstack.compare run --task pyramid3 --seeds 0-24
    python -m cupstack.compare summary --prices prices.json

Latency is measured, not modelled: the simulator pauses during every model call, so on
hardware the robot would wait for each call. The estimated episode time is therefore
robot motion time (simulated) plus API time. Costs are reported in tokens; pass --prices
to also get dollars and the break-even point of the one-time skill-authoring call.
"""
import argparse
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np

from .agent_llm import token_counts
from .task import TASKS, get_task, randomize_starts

OUT = Path("results/comparison")
SKILLS = Path("results/skills")
CONDITIONS = ("skills", "agent_direct", "agent_code")
# Extra, not in the default sweep: Decisions picks every low-level primitive (decision_stack),
# with cup order and arm assignment fixed. Used for the primitives-only demo video.
EXTRA_CONDITIONS = ("fixed_plan",)
MODEL = "gpt-6-luna"
GRIPPER = "pad"              # as in the generalisation study and the agent baselines
TOKEN_KEYS = ("input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens",
              "reasoning_tokens")


# ---------------------------------------------------------------------------------------
# Scenes
# ---------------------------------------------------------------------------------------
def parse_seeds(text):
    seeds = []
    for part in str(text).split(","):
        lo, sep, hi = part.strip().partition("-")
        seeds += list(range(int(lo), int(hi) + 1)) if sep else [int(lo)]
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError(f"bad seed list {text!r}")
    return seeds


def ik_check(task):
    """Each cup's grasp pose is reachable by its reference-plan arm with the other arm home."""
    from .ik import shared_ik, top_down_pose
    from .scene import ARM_NAMES, HOME_YAW, Q_HOME
    ik = shared_ik()
    for arm, cup in task.plan:
        other = ARM_NAMES[1 - ARM_NAMES.index(arm)]
        x, y = task.starts[cup]
        spec = task.cups[cup]
        for z in (spec.height / 2 + spec.grasp_dz, task.z_safe):
            if ik.solve(arm, top_down_pose((x, y, z), HOME_YAW[arm]), Q_HOME[arm], Q_HOME[other]) is None:
                return False
    return True


def scene(task_name, seed, starts="random", check=ik_check):
    """The task for one trial. starts="fixed" ignores the seed (the original start)."""
    task = get_task(task_name, gripper=GRIPPER)
    if starts == "fixed":
        return task
    return randomize_starts(task, seed, check=check)


# ---------------------------------------------------------------------------------------
# Episodes
# ---------------------------------------------------------------------------------------
def library_path(task_name, library):
    """library: "transfer" (authored once for pyramid3), "generated" (for this task) or a path."""
    if library == "transfer":
        return SKILLS / "generated_pyramid3.json"
    if library == "generated":
        return SKILLS / f"generated_{task_name}.json"
    return Path(library)


def variant(condition, hints, library):
    return library if condition == "skills" else hints


def episode_path(out_dir, task_name, condition, var, model, starts, seed, obs_noise=0.0):
    noise = f"__noise{obs_noise * 1000:g}mm" if obs_noise else ""
    return Path(out_dir) / task_name / f"{condition}__{Path(var).stem}__{model}__{starts}{noise}__s{seed}.json"


def run_episode(task, condition, *, model=MODEL, hints="none", library="transfer",
                decisions_client=None, llm=None, verbose=False, obs_noise=0.0, noise_seed=0):
    """One episode. decisions_client / llm override the live API clients (tests)."""
    if condition == "skills":
        from .decisions import DecisionsClient
        from .skill_stack import load_library, run
        path = library_path(task.name, library)
        lib = load_library(str(path))
        client = decisions_client or DecisionsClient(model=model)
        out = run(client, {**lib, "source": f"file:{path.name}"}, task, verbose=verbose,
                  obs_noise=obs_noise, noise_seed=noise_seed)
        out["authoring"] = authoring_cost(path)
    elif condition in ("agent_direct", "agent_code"):
        from .agent_llm import ResponsesLLM
        from .agent_stack import run
        llm = llm or ResponsesLLM(model)
        out = run(llm, task, condition.removeprefix("agent_"), hints, verbose=verbose,
                  obs_noise=obs_noise, noise_seed=noise_seed)
    elif condition == "fixed_plan":
        from .decision_stack import run
        from .decisions import DecisionsClient
        out = run(decisions_client or DecisionsClient(model=model), max_decisions=150,
                  verbose=verbose, task=task)
    else:
        raise ValueError(f"condition must be one of {CONDITIONS + EXTRA_CONDITIONS}")
    out["metrics"] = episode_metrics(out, task)
    return out


def authoring_cost(path):
    """One-time cost of the library: every authoring attempt, including rejected ones."""
    data = json.loads(Path(path).read_text())
    log = data.get("generation_log") or []
    tokens = {k: 0 for k in TOKEN_KEYS}
    for entry in log:
        for k, v in token_counts(entry.get("usage")).items():
            tokens[k] = tokens.get(k, 0) + v
    return {"library": Path(path).name, "model": data.get("model"), "attempts": len(log),
            "latency_s": round(sum(e.get("latency_s") or 0.0 for e in log), 4), **tokens}


def _calls(out):
    """Per-call latency and usage, uniform across both policy families."""
    rows = []
    for r in out.get("decision_log", []):
        if "api_latency_s" not in r or r.get("forced"):     # forced: no model call was made
            continue
        usage = r.get("usage")
        rows.append({"latency_s": float(r["api_latency_s"]),
                     "tokens": token_counts(usage) if usage else None})
    return rows


def episode_metrics(out, task):
    calls = _calls(out)
    lat = [c["latency_s"] for c in calls]
    api_s = float(sum(lat))
    if "sim_time_acting_s" in out:                           # agent: measured from its clock
        acting = float(out["sim_time_acting_s"])
    else:                                                    # skills: minus initial hold and settle check
        acting = float(out["sim_time_s"]) - 1.0 - task.settle
    tokens = None
    if calls and all(c["tokens"] is not None for c in calls):
        tokens = {k: sum(c["tokens"].get(k, 0) for c in calls) for k in TOKEN_KEYS}
    episode = acting + api_s
    return {
        "success": bool(out["success"]), "error": out.get("error"),
        "calls": len(calls), "api_time_s": round(api_s, 4),
        "call_latencies_s": [round(v, 4) for v in lat],
        "first_call_s": round(lat[0], 4) if lat else None,
        "robot_motion_s": round(acting, 3), "episode_time_s": round(episode, 3),
        "waiting_fraction": round(api_s / episode, 4) if episode > 0 else None,
        "tokens": tokens,
    }


def run_sweep(task_name, seeds, conditions=CONDITIONS, *, model=MODEL, hints="none",
              library="transfer", starts="random", out_dir=OUT, overwrite=False,
              make_clients=None, verbose=True, obs_noise=0.0):
    """make_clients(condition) -> {"decisions_client": ..., "llm": ...} overrides (tests)."""
    written = []
    for seed in seeds:
        task = scene(task_name, seed, starts)
        for condition in conditions:
            var = variant(condition, hints, library)
            path = episode_path(out_dir, task_name, condition, var, model, starts, seed, obs_noise)
            if path.exists() and not overwrite:
                continue
            t0 = time.perf_counter()
            clients = make_clients(condition) if make_clients else {}
            # API and execution failures end the episode inside the policy and are recorded;
            # anything raised here is a setup error and stops the sweep (rerun to resume).
            # The noise stream is seeded per episode, so a noisy rerun of a seed is reproducible.
            out = run_episode(task, condition, model=model, hints=hints, library=library,
                              verbose=False, obs_noise=obs_noise, noise_seed=10_000 + seed, **clients)
            out.update(comparison={"task": task_name, "condition": condition, "variant": var,
                                   "model": model, "starts": starts, "seed": seed,
                                   "obs_noise": obs_noise,
                                   "start_xy": {c: list(xy) for c, xy in task.starts.items()}})
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(out, indent=2, allow_nan=False, default=_json_default) + "\n")
            written.append(path)
            if verbose:
                m = out["metrics"]
                print(f"seed {seed:3d} {condition:12s} success={m['success']!s:5s} calls={m['calls']:3d} "
                      f"api={m['api_time_s']:7.2f}s episode={m['episode_time_s']:6.1f}s "
                      f"({time.perf_counter() - t0:5.0f}s wall) {m['error'] or ''}", flush=True)
    return written


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serialisable")


# ---------------------------------------------------------------------------------------
# Statistics (no SciPy dependency)
# ---------------------------------------------------------------------------------------
def wilson(k, n, z=1.959964):
    if n == 0:
        return (None, None)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3))


def binom_two_sided(k, n):
    """Exact two-sided binomial test of k successes in n trials at p = 0.5."""
    if n == 0:
        return 1.0
    probs = [math.comb(n, i) / 2 ** n for i in range(n + 1)]
    return float(f"{min(1.0, sum(p for p in probs if p <= probs[k] * (1 + 1e-9))):.3g}")


def quantile(values, q):
    values = sorted(values)
    if not values:
        return None
    return float(np.quantile(values, q))


def bootstrap_median_ci(values, reps=10000, seed=0):
    values = np.asarray(values, float)
    if len(values) < 2:
        return (None, None)
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(values, (reps, len(values)), replace=True), axis=1)
    return tuple(round(float(v), 3) for v in np.quantile(meds, [0.025, 0.975]))


def _r(value, digits=3):
    return None if value is None else round(float(value), digits)


# ---------------------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------------------
def load(out_dir=OUT, task=None):
    runs = []
    for path in sorted(Path(out_dir).glob(f"{task or '*'}/*__s*.json")):
        run = json.loads(path.read_text())
        if "comparison" in run and "metrics" in run:
            run["_file"] = str(path)
            runs.append(run)
    return runs


def _key(run):
    c = run["comparison"]
    return (c["task"], c["condition"], c["variant"], c["model"], c["starts"], c.get("obs_noise", 0.0))


def _price(tokens, model, prices, calls=0):
    """Dollars for one episode's tokens; None if this model has no price or tokens are unknown."""
    p = (prices or {}).get(model)
    if p is None or tokens is None:
        return None
    # Cache reads and cache writes are both included in input_tokens (OpenAI usage semantics).
    cached = tokens.get("cached_input_tokens", 0)
    written = tokens.get("cache_write_tokens", 0)
    dollars = ((tokens["input_tokens"] - cached - written) * p.get("input", 0.0)
               + cached * p.get("cached_input", p.get("input", 0.0))
               + written * p.get("cache_write", p.get("input", 0.0))
               + tokens["output_tokens"] * p.get("output", 0.0)) / 1e6
    return dollars + calls * p.get("per_call", 0.0)


def summarise(runs, prices=None):
    groups = {}
    for run in runs:
        groups.setdefault(_key(run), []).append(run)
    rows = []
    order = lambda kv: (kv[0][0], CONDITIONS.index(kv[0][1]) if kv[0][1] in CONDITIONS else 99, kv[0][2:])
    for key, group in sorted(groups.items(), key=order):
        task, condition, var, model, starts, obs_noise = key
        m = [r["metrics"] for r in group]
        n, k = len(m), sum(x["success"] for x in m)
        lat = [v for x in m for v in x["call_latencies_s"]]
        known = [x["tokens"] for x in m if x["tokens"] is not None]
        cost = [_price(x["tokens"], model, prices, x["calls"]) for x in m]
        cost = [c for c in cost if c is not None]
        row = {
            "task": task, "condition": condition, "variant": var, "model": model, "starts": starts,
            "obs_noise": obs_noise, "n": n, "successes": k, "success_rate": _r(k / n), "success_ci95": wilson(k, n),
            "calls_median": _r(statistics.median(x["calls"] for x in m), 1),
            "call_latency_p50_s": _r(quantile(lat, 0.5)), "call_latency_p95_s": _r(quantile(lat, 0.95)),
            "api_time_median_s": _r(statistics.median(x["api_time_s"] for x in m), 2),
            "api_time_iqr_s": [_r(quantile([x["api_time_s"] for x in m], q), 2) for q in (0.25, 0.75)],
            "first_call_median_s": _r(statistics.median(x["first_call_s"] for x in m
                                                        if x["first_call_s"] is not None), 2)
            if any(x["first_call_s"] is not None for x in m) else None,
            "robot_motion_median_s": _r(statistics.median(x["robot_motion_s"] for x in m), 1),
            "episode_time_median_s": _r(statistics.median(x["episode_time_s"] for x in m), 1),
            "waiting_fraction_median": _r(statistics.median(x["waiting_fraction"] for x in m
                                                            if x["waiting_fraction"] is not None))
            if any(x["waiting_fraction"] is not None for x in m) else None,
            "tokens_reported": f"{len(known)}/{n}",
            "input_tokens_median": _r(statistics.median(t["input_tokens"] for t in known), 0) if known else None,
            "output_tokens_median": _r(statistics.median(t["output_tokens"] for t in known), 0) if known else None,
            "tokens_per_success": _r(sum(t["input_tokens"] + t["output_tokens"] for t in known) / k, 0)
            if known and k and len(known) == n else None,
            "cost_median_usd": _r(statistics.median(cost), 5) if cost else None,
            "cost_per_success_usd": _r(sum(cost) / k, 5) if cost and k and len(cost) == n else None,
        }
        if condition == "skills":
            row["authoring"] = group[0].get("authoring")
            row["authoring_cost_usd"] = _r(_price(row["authoring"], (row["authoring"] or {}).get("model"),
                                                  prices), 5) if row["authoring"] else None
        rows.append(row)
    return rows, paired(runs, rows, prices)


def paired(runs, rows, prices=None):
    """skills vs every other group on the seeds both ran (same task and starts).

    Groups are (condition, variant, model, obs_noise), so a gpt-6-luna skills run is also
    compared against a gpt-6-sol baseline or a hinted baseline on the same seeds. Groups are
    paired only at the same observation-noise level (noisy skills vs equally noisy baselines)."""
    by = {}
    for run in runs:
        c = run["comparison"]
        by.setdefault((c["task"], c["starts"]), {}).setdefault(
            (c["condition"], c["variant"], c["model"], c.get("obs_noise", 0.0)), {})[c["seed"]] = run
    out = []
    for (task, starts), conds in sorted(by.items()):
        for (sc, sv, sm, sn), skills in sorted(conds.items()):
            if sc != "skills":
                continue
            for (oc, ov, om, on), other in sorted(conds.items()):
                if oc == "skills" or on != sn:
                    continue
                seeds = sorted(set(skills) & set(other))
                if not seeds:
                    continue
                s = [skills[i]["metrics"] for i in seeds]
                o = [other[i]["metrics"] for i in seeds]
                only_s = sum(a["success"] and not b["success"] for a, b in zip(s, o))
                only_o = sum(b["success"] and not a["success"] for a, b in zip(s, o))
                api_ratio = [b["api_time_s"] / a["api_time_s"] for a, b in zip(s, o) if a["api_time_s"] > 0]
                ep_ratio = [b["episode_time_s"] / a["episode_time_s"] for a, b in zip(s, o) if a["episode_time_s"] > 0]
                faster = sum(a["api_time_s"] < b["api_time_s"] for a, b in zip(s, o))
                ties = sum(a["api_time_s"] == b["api_time_s"] for a, b in zip(s, o))
                row = {
                    "task": task, "starts": starts, "skills": sv, "skills_model": sm,
                    "baseline": f"{oc}/{ov}", "baseline_model": om, "obs_noise": sn,
                    "paired_seeds": len(seeds),
                    "both_succeed": sum(a["success"] and b["success"] for a, b in zip(s, o)),
                    "skills_only": only_s, "baseline_only": only_o,
                    "neither": sum(not a["success"] and not b["success"] for a, b in zip(s, o)),
                    "mcnemar_exact_p": binom_two_sided(only_s, only_s + only_o),
                    "api_time_ratio_median": _r(statistics.median(api_ratio), 2) if api_ratio else None,
                    "api_time_ratio_ci95": bootstrap_median_ci(api_ratio),
                    "episode_time_ratio_median": _r(statistics.median(ep_ratio), 2) if ep_ratio else None,
                    "episode_time_ratio_ci95": bootstrap_median_ci(ep_ratio),
                    "skills_faster_api": f"{faster}/{len(seeds) - ties}",
                    "sign_test_p": binom_two_sided(faster, len(seeds) - ties),
                }
                row.update(_break_even(rows, task, starts, (sv, sm), (oc, ov, om), sn))
                out.append(row)
    return out


def _break_even(rows, task, starts, skills_key, other_key, noise=0.0):
    """Episodes after which the one-time authoring call has paid for itself."""
    def get(c, v, m):
        return next((r for r in rows if (r["task"], r["condition"], r["variant"], r["model"], r["starts"],
                                         r.get("obs_noise", 0.0)) == (task, c, v, m, starts, noise)), None)
    s, o = get("skills", *skills_key), get(*other_key)
    out = {"break_even_episodes_api_time": None, "break_even_episodes_cost": None}
    if not s or not o or not s.get("authoring"):
        return out
    saved = o["api_time_median_s"] - s["api_time_median_s"]
    if saved > 0:
        out["break_even_episodes_api_time"] = _r(s["authoring"]["latency_s"] / saved, 2)
    if s.get("authoring_cost_usd") is not None and s["cost_median_usd"] is not None \
            and o["cost_median_usd"] is not None and o["cost_median_usd"] > s["cost_median_usd"]:
        out["break_even_episodes_cost"] = _r(s["authoring_cost_usd"] /
                                             (o["cost_median_usd"] - s["cost_median_usd"]), 2)
    return out


def _fmt(v):
    if v is None:
        return "n/a"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return str(v)


GROUP_COLUMNS = (
    ("task", "task"), ("condition", "condition"), ("variant", "variant"), ("model", "model"),
    ("starts", "starts"), ("obs_noise", "obs noise (m)"), ("success", "success"), ("success_ci95", "95% CI"),
    ("calls_median", "calls"), ("call_latency_p50_s", "call p50 (s)"), ("call_latency_p95_s", "call p95 (s)"),
    ("api_time_median_s", "API / episode (s)"), ("api_time_iqr_s", "IQR"),
    ("first_call_median_s", "first call (s)"), ("robot_motion_median_s", "motion (s)"),
    ("episode_time_median_s", "episode est. (s)"), ("waiting_fraction_median", "waiting"),
    ("input_tokens_median", "in tok"), ("output_tokens_median", "out tok"),
    ("tokens_per_success", "tok / success"), ("cost_per_success_usd", "$ / success"),
)
PAIR_COLUMNS = (
    ("task", "task"), ("starts", "starts"), ("obs_noise", "obs noise (m)"), ("baseline", "baseline"),
    ("baseline_model", "baseline model"),
    ("paired_seeds", "seeds"),
    ("both_succeed", "both ok"), ("skills_only", "skills only"), ("baseline_only", "baseline only"),
    ("mcnemar_exact_p", "McNemar p"), ("api_time_ratio_median", "API time ratio"),
    ("api_time_ratio_ci95", "95% CI"), ("episode_time_ratio_median", "episode time ratio"),
    ("episode_time_ratio_ci95", "95% CI"), ("skills_faster_api", "skills faster"),
    ("sign_test_p", "sign p"), ("break_even_episodes_api_time", "break-even (time)"),
    ("break_even_episodes_cost", "break-even ($)"),
)


def markdown(rows, pairs):
    def table(cols, data):
        lines = ["| " + " | ".join(t for _, t in cols) + " |", "|" + "---|" * len(cols)]
        for r in data:
            cells = [f"{r['successes']}/{r['n']}" if k == "success" else _fmt(r.get(k)) for k, _ in cols]
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)
    text = "## Per condition\n\n" + table(GROUP_COLUMNS, rows)
    if pairs:
        text += ("\n\n## Paired: skills vs baseline (same seeds)\n\nRatios are baseline / skills, "
                 "per seed, then the median (bootstrap 95% CI). McNemar and sign tests are exact.\n\n"
                 + table(PAIR_COLUMNS, pairs))
    authored = [r for r in rows if r.get("authoring")]
    if authored:
        a = authored[0]["authoring"]
        text += (f"\n\nOne-time skill authoring ({a['library']}, {a['model']}): {a['attempts']} call(s), "
                 f"{a['latency_s']:.1f} s, {a['input_tokens']} input / {a['output_tokens']} output tokens.")
    return text + "\n"


def failure_list(runs):
    return [f"- {Path(r['_file']).name}: {r['metrics']['error']}" for r in runs if not r["metrics"]["success"]]


def _plot_label(k, keys):
    """Short multi-line tick label; shows only the fields that vary between groups."""
    task, condition, var, model, starts, noise = k
    short = {"skills": "skills", "agent_direct": "direct", "agent_code": "code"}.get(condition, condition)
    lines = [short]
    variant = Path(var).stem.replace("generated_", "lib:") if condition == "skills" else f"hints:{var}"
    if len({x[2] for x in keys}) > 1:
        lines.append(variant)
    if len({x[3] for x in keys}) > 1:
        lines.append(model.replace("gpt-6-", ""))
    if len({x[5] for x in keys}) > 1 and noise:
        lines.append(f"noise {noise * 1000:g} mm")
    if len({x[0] for x in keys}) > 1:
        lines.append(task)
    return "\n".join(lines)


def plot(runs, path):
    """Per-episode API time (log scale) and the estimated episode time split, per condition."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"skills": "#257de0", "agent_direct": "#f47230", "agent_code": "#00b894"}
    keys = sorted({_key(r) for r in runs}, key=lambda k: (k[0], CONDITIONS.index(k[1])
                                                          if k[1] in CONDITIONS else 9,
                                                          k[3] != MODEL, k[3], k[2] != "none", k[2], k[5]))
    if not keys:
        return None
    labels = [_plot_label(k, keys) for k in keys]
    width = max(11.0, 2 * 1.15 * len(keys) + 1.5)          # room for every tick label
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(width, 4.6), constrained_layout=True)
    rng = np.random.default_rng(0)
    for i, k in enumerate(keys):
        m = [r["metrics"] for r in runs if _key(r) == k]
        y = np.array([max(x["api_time_s"], 1e-3) for x in m])
        ok = np.array([x["success"] for x in m])
        jitter = rng.uniform(-0.12, 0.12, len(y))
        c = colors.get(k[1], "#6a4ce2")
        a1.scatter(i + jitter[ok], y[ok], s=36, color=c, edgecolor="white", linewidth=1.5, zorder=3)
        a1.scatter(i + jitter[~ok], y[~ok], s=40, marker="x", color="#191919", linewidth=1.5, zorder=4)
        a1.hlines(np.median(y), i - 0.25, i + 0.25, color="#191919", linewidth=2, zorder=5)
        motion = statistics.median(x["robot_motion_s"] for x in m)
        api = statistics.median(x["api_time_s"] for x in m)
        a2.bar(i, motion, width=0.6, color="#cccccc", edgecolor="white", linewidth=2)
        a2.bar(i, api, bottom=motion, width=0.6, color=c, edgecolor="white", linewidth=2)
        a2.text(i, motion + api + 0.5, f"{api:.1f} s\nwaiting", ha="center", va="bottom",
                fontsize=7, color="#191919")
    for ax in (a1, a2):
        ax.set_xticks(range(len(keys)), labels, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors="#666666")
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
    a1.set_yscale("log")
    from matplotlib.ticker import FuncFormatter, NullFormatter
    a1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a1.yaxis.set_minor_formatter(NullFormatter())
    a1.set_ylabel("API time per episode (s, log)", color="#191919")
    a1.set_title("Model time per episode (bar = median, x = failed)", fontsize=10, loc="left")
    a2.set_ylabel("estimated episode time (s)", color="#191919")
    a2.set_title("Median episode: robot motion (gray) + waiting on the model", fontsize=10, loc="left")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------
def preflight(model=MODEL):
    """One minimal call per endpoint with the comparison model; checks that both work."""
    from .agent_llm import ResponsesLLM
    from .decisions import DecisionsClient
    report = {}
    d = DecisionsClient(model=model).next_action({"note": "connectivity check"},
                                                 {"a": "choose this", "b": "or this"},
                                                 task_text="Pick either option.")
    report["decisions"] = {"model": model, "latency_s": round(d.api_latency_s, 3), "usage": d.usage}
    schema = {"type": "object", "additionalProperties": False, "required": ["ok"],
              "properties": {"ok": {"type": "boolean"}}}
    reply, rec = ResponsesLLM(model).complete_json('Reply {"ok": true}.', "check", schema)
    report["responses"] = {"model": model, "reply": reply, "latency_s": round(rec.api_latency_s, 3),
                           "input_tokens": rec.input_tokens, "output_tokens": rec.output_tokens}
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pf = sub.add_parser("preflight", help="one tiny live call to each endpoint")
    pf.add_argument("--model", default=MODEL)
    sd = sub.add_parser("seeds", help="print the start configuration of each seed (no API)")
    r = sub.add_parser("run", help="run the paired sweep")
    for p in (sd, r):
        p.add_argument("--task", default="pyramid3", choices=sorted(TASKS))
        p.add_argument("--seeds", default="0-24", help="e.g. 0-24 or 0,3,7")
        p.add_argument("--starts", default="random", choices=("random", "fixed"))
    r.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS + EXTRA_CONDITIONS)
    r.add_argument("--model", default=MODEL, help="per-step model for every condition")
    r.add_argument("--hints", default="none", choices=("none", "author"), help="agent baselines only")
    r.add_argument("--library", default="transfer",
                   help="skills only: transfer (authored once for pyramid3), generated, or a path")
    r.add_argument("--out-dir", default=str(OUT))
    r.add_argument("--overwrite", action="store_true")
    r.add_argument("--obs-noise", type=float, default=0.0,
                   help="std. dev. (m) of seeded Gaussian noise on observed cup x, y; off by default")
    s = sub.add_parser("summary", help="tables, paired statistics and a figure")
    s.add_argument("--task", choices=sorted(TASKS))
    s.add_argument("--out-dir", default=str(OUT))
    s.add_argument("--prices", help='JSON: {"model": {"input": $/1M, "cached_input": $/1M, '
                                    '"output": $/1M, "per_call": $}}')
    args = ap.parse_args()

    if args.cmd in ("preflight", "run"):
        from .agent_stack import load_env_key
        load_env_key()
    if args.cmd == "preflight":
        print(json.dumps(preflight(args.model), indent=2))
        return 0
    if args.cmd == "seeds":
        for seed in parse_seeds(args.seeds):
            t = scene(args.task, seed, args.starts)
            print(seed, json.dumps({c: list(xy) for c, xy in t.starts.items()}))
        return 0
    if args.cmd == "run":
        run_sweep(args.task, parse_seeds(args.seeds), args.conditions, model=args.model,
                  hints=args.hints, library=args.library, starts=args.starts,
                  out_dir=args.out_dir, overwrite=args.overwrite, obs_noise=args.obs_noise)
        return 0
    prices = json.loads(Path(args.prices).read_text()) if args.prices else None
    runs = load(args.out_dir, args.task)
    rows, pairs = summarise(runs, prices)
    text = markdown(rows, pairs)
    fails = failure_list(runs)
    if fails:
        text += "\nFailed episodes:\n" + "\n".join(fails) + "\n"
    out = Path(args.out_dir) / args.task if args.task else Path(args.out_dir)   # one summary per task
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text(text)
    (out / "summary.json").write_text(json.dumps({"groups": rows, "paired": pairs}, indent=2) + "\n")
    fig = plot(runs, out / "comparison.png")
    print(text)
    if fig:
        print(f"wrote {fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
