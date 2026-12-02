# Confidence-Aware Decision-Making for Dual-Arm Robotic Cup Stacking
6.4210 Robotic Manipulation final project — Vineet Saravanan, Akshar Cowlagi, Ishaan Vohra

## Status: scripted baseline + live Decisions API fixed-start pyramid verified

A Drake simulation of two KUKA iiwa7 arms with Schunk WSG-50 grippers builds a three-cup
pyramid (two base cups, one on top) with a scripted sequence of motion primitives.

```
pip install -r requirements.txt
python -m cupstack.scripted_stack --html results/scripted_stack.html --json results/scripted_stack.json
python -m pytest -q      # ~1 min; includes the full scripted run
```
`--html` writes a self-contained Meshcat replay (open in a browser; use it for the video).
Models (iiwa7, WSG) are fetched by Drake on first use, so the first run needs network access.

### Result (`results/scripted_stack.json`)
| cup | placement error |
|---|---|
| base-left (left arm) | 4.8 mm |
| base-right (right arm) | 5.5 mm |
| top (left arm) | 10.5 mm |

The recorded run places every cup within 2 cm of its pyramid slot after a 3 s hold.
The original scripted evaluator does not explicitly measure stationarity.
~30 s simulated time, ~1 min wall clock.

### Layout
| file | role |
|---|---|
| `cupstack/scene.py` | Plant/diagram: table, 2×(iiwa7 + WSG), cups, inverse-dynamics arm control, WSG position control, Meshcat |
| `cupstack/ik.py` | Collision-aware IK (self, arm–arm, arm–table via min-distance constraint), Cartesian paths, joint trajectories |
| `cupstack/executor.py` | `DualArmSim`: plays trajectories / gripper commands at 100 Hz, state queries (cup poses, finger width) |
| `cupstack/primitives.py` | Primitive library: `approach, move_delta, lower, lift, grasp, release, retreat, transport, park, reobserve`; each returns a `PrimitiveResult` (ok, sim time, info) |
| `cupstack/scripted_stack.py` | Scripted pyramid + success metrics |
| `cupstack/decisions.py` | Decisions API client, answer validation, separate choice probability and API confidence |
| `cupstack/decision_stack.py` | **The Decisions policy**: observations, grounded primitive options, closed-loop execution, decision logs |
| `cupstack/task.py` | Task variants (3-cup, small-cup, mixed-size and 6-cup pyramids), seeded random starts |
| `cupstack/world.py` | Measured scene state (poses, slot occupancy, holding), optional observation noise, settle check |
| `cupstack/robot_api.py`, `agent_stack.py`, `agent_llm.py`, `agent_sandbox.py` | Agent-only baselines: an LLM drives the robot through raw commands or a program |
| `cupstack/compare.py` | Paired, seeded, interleaved sweeps; statistics, prices, figure |
| `cupstack/failures.py`, `confidence.py` | Failure-mode classifier; confidence (p_choice) analysis |
| `cupstack/video.py` | Offline replay of a logged episode to MP4 with model-wait holds and a decision panel |

### Modelling choices / known simplifications
- Cups are solid cylinders (r = 4 cm, h = 9 cm, 0.1 kg), compliant-hydroelastic, μ = 1. The top cup rests on the flat tops of two base cups spaced 10 cm apart (no nesting).
- Fingers pinch along world x for every grasp so the fingers never touch neighbouring cups.
- Cups are not in the IK collision model (only arms, hands, table); cup collisions are caught in simulation, not planning. The feasibility filter for the model-driven phase should add them.
- Observations are exact simulator poses (noise injection comes in a later milestone).
- The IK uses a retry ladder (looser tolerance, then re-seed from home) because SNOPT occasionally fails on a feasible waypoint.

### Progress Update 2 (Nov 13)
The Decisions integration below wraps `Primitives` as the `next_action` option set,
logs `p_choice` and API confidence, and runs closed-loop from the same fixed starts.

### Decisions API integration

The scripted baseline is unchanged. `cupstack/decisions.py` calls the official
[`POST /v1/decisions`](https://developers.openai.com/api/docs/guides/decisions)
with `gpt-6-luna` and a named `choice` question, `next_action`.
`cupstack/decision_stack.py` grounds the existing primitives in the latest measured
poses, executes one selected primitive, and observes again. Cup order and arm
assignment reuse `PLAN`; motion selection comes from the API. Options have fixed
arguments and state guards (for example, release is offered only near the target).
Approach and transport are omitted when their destination is already reached, so
the model cannot repeatedly select an already-completed move. History entries
identify their arm and cup so earlier cups' actions do not obscure current progress.
Nominal descent distances preserve the scripted baseline's fixed steps; away from
the nominal pre-grasp/pre-place poses, lower distances use measured hand height.
The set is deliberately small for this milestone, rather than padding it to 5–15
choices. `reobserve` remains available at every decision.

Use Python 3.12 (the system `python` may be Python 2):

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
export OPENAI_API_KEY="your-key"
python -m cupstack.decision_stack --json results/decision_stack.json --html results/decision_stack.html
python -m pytest -q
```

You can also copy `.env.example` to `.env`, add your key there, and run without
exporting it in your shell (`.env` is git-ignored):

```sh
uv run --env-file .env .venv/bin/python -m cupstack.decision_stack --html results/decision_stack.html
```

`--max-decisions` defaults to 100; `--timeout` bounds each API call at 30 seconds.
API refusals, invalid responses, primitive failures, and exhausted budgets end the
trial with `success: false` and an error in the JSON. No scripted fallback is used.
The simulation holds its state while waiting for the API; calls happen between
primitives, outside the 100 Hz command loop.

Each decision logs its observation, offered actions and arguments, selected action,
full option distribution, `p_choice` (the selected option's probability), separate
`api_confidence`, API latency, decision-to-action latency, and primitive result.
The final result also includes placement errors throughout a three-second settling
window. A primitive's `ok` is its existing execution/IK/gripper check; it does not
prove physical success. Neither confidence score is treated as a safety probability.

Scope remains fixed starts and exact simulator observations. Confidence scaling,
noise, randomized starts, recovery, model-selected arms, and cup-aware collision
filtering remain future work. Existing IK checks arm/self/table collisions during
primitive planning; offered options are **not** certified collision-free against cups.
Tests include a full fixed-start simulation with a deterministic API test double,
plus request/response and action-guard validation.

### Verified live run (Nov 8, 2026)

`results/decision_stack.json` records a successful run using the real `gpt-6-luna`
Decisions API: 30 decisions (including 3 reobservations), 30.77 s simulated time,
and 41.70 s wall time. Final placement errors were 4.9 mm, 5.4 mm, and 8.9 mm.
All cups remained within 2 cm throughout the sampled three-second settling window
(the largest observed error was 9.0 mm). Median API latency was 0.285 s; p95 was
0.426 s. Every decision logs its offered options, selected probability, separate
API confidence, and execution outcome. `results/decision_stack.html` is the local
self-contained replay (generated HTML remains git-ignored).

This verifies the fixed-start integration milestone with one live successful trial;
reliability comparisons and confidence calibration remain later experiments.

### Simulation changes for the new tasks (Nov 19)

- **Task variants** (`cupstack/task.py`): `pyramid3` (original), `pyramid3_small`
  (r = 3 cm, h = 7 cm), `pyramid3_mixed` (standard base, small top) and `pyramid6` (3 + 2 + 1).
- **Pad gripper**: the stock WSG touches through four 1 mm spheres per finger; on a cylinder
  only one touches, so a pinched cup pivots freely and swung about ±30° on long carries.
  `gripper="pad"` removes the spheres and makes the finger boxes rigid-hydroelastic (tilt < 2°).
  The original `pyramid3` keeps the stock gripper; every comparison run uses the pad gripper.
- **IK jump limit**: Cartesian paths reject waypoint solutions that change any joint by more
  than 0.8 rad (a re-seeded IK solve could switch branches and whip the arm).
- Slot occupancy requires the cup to be upright; `pyramid6` uses 4 cm base gaps.

### Progress Update 4: paired latency / cost comparison (Nov 25)

The question: does the **Decisions API policy** (gpt-6-luna choosing among grounded robot
primitives, `decision_stack`) match **agent-only baselines** (gpt-6-luna driving the robot
directly) on success, at lower model latency and cost?

| | Decisions API policy | Agent-only baselines |
|---|---|---|
| What the model does each step | picks one offered, state-filtered primitive (multiple choice) | `direct`: emits ≤ 12 raw robot commands per call, re-called after each batch; `code`: writes a Python program against the raw commands, re-called if it ends early |
| Output | a choice + probabilities (no output tokens billed) | JSON commands / a program (output tokens billed) |
| Budget | 150 decisions | `direct`: 30 calls; `code`: 4 programs |
| State | privileged scene/state JSON | the same |

What is controlled (`cupstack/compare.py`):
- **Same per-step model everywhere** (`gpt-6-luna`), plus a `gpt-6-sol` reference row for the baselines.
- **Same scenes, paired by seed.** `task.randomize_starts` moves every cup up to 5 cm from its
  nominal start, deterministically from (task, seed), rejecting crowded or unreachable draws
  (real IK). Seed `i` is the same scene for every condition.
- **Interleaved order**, so API latency drift affects all conditions alike; finished episodes
  are skipped, so an interrupted sweep resumes.
- **Matched metrics:** per-call latency (p50/p95); per episode: model calls, API time, robot
  motion time, estimated episode time (motion + API time, since the sim pauses during calls),
  fraction of time waiting, tokens, and dollars from `prices.json`.
- **Statistics:** Wilson 95% CIs, exact McNemar on paired successes, per-seed time ratios with
  bootstrap CIs, exact sign test.
- **Fairness checks:** `--hints author` gives the baselines procedural guidance (grasp from
  above, release just above the seat, rise before moving, park); `--model gpt-6-sol`.
- **Observation noise:** `--obs-noise σ` adds seeded Gaussian noise (σ per axis, x and y) to
  each cup's estimated position, redrawn at every observation; success is judged on true poses.
  Implemented for the baselines; not yet for the Decisions policy.

```sh
python -m cupstack.compare preflight                            # 2 tiny live calls
python -m cupstack.compare run --task pyramid3 --seeds 0-24     # decisions, agent_direct, agent_code
python -m cupstack.compare run --task pyramid3 --seeds 0-24 --conditions agent_direct agent_code --hints author
python -m cupstack.compare summary --task pyramid3 --prices prices.json
python -m cupstack.failures
```

## Results (Nov 25 – Dec 2, 2026)

**Status: the Decisions-policy sweep has not been run yet.** The comparison sweeps were
originally run against an earlier hierarchical policy that has since been removed from the
project; those runs were deleted with it. What remains are the agent-baseline results
(below) and one Decisions-policy demo episode. The head-to-head tables need
`python -m cupstack.compare run --task pyramid3 --seeds 0-24 --conditions decisions` (and
`pyramid6`) before they can be written.

Prices (`prices.json`, OpenAI Standard tier, checked 2026-11-25): gpt-6-luna $0.10 input /
$0.01 cached / $0.125 cache write / $0.50 output per 1M tokens; gpt-6-sol $2.00 / $0.20 /
$2.50 / $10.00. The Decisions API bills gpt-6-luna input only and does not charge output.

### Decisions policy: demo episode (pyramid3, seed 8)

One live episode (`results/primitives_demo/`), video `videos/5_decisions_primitives.mp4`:
stacked in **33.2 s** (26.4 s robot motion), **27 Decisions calls**, **6.8 s** waiting on the
model. On the same scene, agent_direct with gpt-6-luna failed after 30 calls (198 s waiting)
and with gpt-6-sol succeeded in 58.0 s (4 calls, 15.9 s waiting). One episode; not a result.

### Agent-only baselines (25 seeds per row, random starts, pad gripper)

| task | policy | model | success [95% CI] | calls | call p50 | model wait / ep | episode | $ / success |
|---|---|---|---|---|---|---|---|---|
| pyramid3 | agent_direct | luna | 22/25 [0.70, 0.96] | 7 | 6.03 s | 39.0 s | 76.3 s | $0.0101 |
| pyramid3 | agent_code | luna | 24/25 [0.81, 0.99] | 1 | 12.9 s | 15.0 s | 48.1 s | $0.0017 |
| pyramid3 | agent_direct + hints | luna | 25/25 [0.87, 1.00] | 3 | 5.22 s | 15.5 s | 45.2 s | $0.0020 |
| pyramid3 | agent_code + hints | luna | 25/25 [0.87, 1.00] | 1 | 12.1 s | 12.4 s | 42.0 s | $0.0013 |
| pyramid3 | agent_direct | sol | 25/25 [0.87, 1.00] | 3 | 4.29 s | 13.6 s | 51.6 s | $0.0372 |
| pyramid3 | agent_code | sol | 25/25 [0.87, 1.00] | 1 | 8.91 s | 9.87 s | 54.9 s | $0.0209 |
| pyramid6 | agent_direct | luna | 22/25 [0.70, 0.96] | 14 | 6.10 s | 80.2 s | 161.5 s | $0.0152 |
| pyramid6 | agent_code | luna | 17/25 [0.48, 0.83] | 2 | 18.4 s | 31.5 s | 91.9 s | $0.0058 |

With procedural guidance the luna baselines reach 25/25 on pyramid3, so their unhinted
failures are mostly missing know-how rather than the model. gpt-6-sol is perfect and the
fastest baseline per episode. From 3 to 6 cups, agent_direct's model wait doubles (39 → 80 s).

### Observation noise (agent baselines, pyramid3, 25 seeds each)

| policy | no noise | σ = 5 mm | σ = 10 mm | model wait / ep at 10 mm |
|---|---|---|---|---|
| agent_direct (luna) | 22/25 | 24/25 | 19/25 | 38.5 s |
| agent_code (luna) | 24/25 | 24/25 | 13/25 | 45.8 s |

σ is per axis; the radial error is larger (median 1.18σ, 95% within 2.45σ, i.e. 24.5 mm at
10 mm against a 20 mm placement tolerance). At 10 mm, agent_code's model wait triples
(15 → 46 s) as it rewrites failed programs.

### Failure modes (`cupstack/failures.py`, `results/comparison/failures.md`)

Each failed episode is classified from its last recorded state (the state in the baseline's
last prompt), its true final slot errors, its refused commands and its stop reason.

| task / condition | failed / 25 | tilted on stack | knocked over | released off target | noise misread a placed cup | motion refused (IK), never recovered | budget, no physical fault |
|---|---|---|---|---|---|---|---|
| pyramid3 / agent_direct | 3 | 1 | 1 | 0 | – | 1 | 0 |
| pyramid3 / agent_code | 1 | 0 | 0 | 0 | – | 1 | 0 |
| pyramid3 / hinted and sol baselines (4 groups) | 0 / 100 | 0 | 0 | 0 | – | 0 | 0 |
| pyramid6 / agent_direct | 3 | 0 | 2 | 0 | – | 1 | 0 |
| pyramid6 / agent_code | 8 | 0 | 0 | 0 | – | 8 | 0 |
| pyramid3 / agent_direct, 5 mm | 1 | 0 | 1 | 0 | 0 | 0 | 0 |
| pyramid3 / agent_code, 5 mm | 1 | 0 | 0 | 0 | 0 | 1 | 0 |
| pyramid3 / agent_direct, 10 mm | 6 | 0 | 5 | 1 | 0 | 0 | 0 |
| pyramid3 / agent_code, 10 mm | 12 | 0 | 5 | 3 | 1 | 1 | 2 |

agent_code always ends by exhausting its 4 programs, typically while holding a cup after
several IK-refused moves; agent_direct by its 30-call budget, or by declaring done too early.

### Confidence

`cupstack/confidence.py` measures whether the Decisions policy's `p_choice` and
`api_confidence` predict a failed action or episode (AUROC with an episode-level bootstrap CI,
10-bin reliability diagram, ECE; flagged as not meaningful below 5 failures). It runs on
`decisions__*` episodes, so it has no results until the Decisions-policy sweep exists.

### Videos (`videos/`, rendered offline by `cupstack/video.py`)

All on pyramid3, seed 8, 2× speed; the clock is episode time (motion + measured model wait):
`2_baseline_luna_fails.mp4`, `3_baseline_sol_slow.mp4`, and `5_decisions_primitives.mp4`
(the Decisions policy, with a side panel of every action's probability at each decision).

### Threats to validity

- **Simulation only**, with exact observations except in the noise runs; no perception,
  hardware or disturbances.
- **Privileged state** for every policy (exact poses, slot occupancy, holding flags).
- **Latency measured from our network**, in one session; episode time adds API time to
  simulated motion time, assuming the robot waits for each call.
- **25 seeds per condition**; Wilson CIs are wide (25/25 has a lower bound of 0.87).
- **Budgets shape baseline failures**; larger budgets trade success against latency and cost.
- **The Decisions policy fixes cup order and arm assignment** (its plan is given); the
  baselines choose those themselves.
