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
| `cupstack/decision_stack.py` | Observations, grounded primitive options, closed-loop execution, decision logs and replay |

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

### Progress Update 3: generalisable primitives (Nov 19)

Two-level action vocabulary, so the Decisions policy is no longer tied to one task:

- **General primitives** (`cupstack/skills.py`): `move_to`, `move_linear`, `move_delta`,
  `grasp`, `release`, `home`, `wait`, with targets given symbolically (the grasp point of a
  cup, the top of a slot) and resolved from measured state at execution time.
- **Skills**: parameterised sequences of general primitives with preconditions over a fixed
  predicate vocabulary (`hand_empty`, `holding`, `slot_ready`, `fits`, `reachable`, ...).
  They are hand-written (`HANDWRITTEN`) or **authored by an LLM** (`cupstack/skill_agent.py`,
  `gpt-6-sol`, Responses API with a strict JSON schema) from the scene description alone.
  Every library is validated; invalid ones are returned to the author with the error.
- **Feasibility filter**: skill instances are offered only when their preconditions hold,
  every arm/target pair is reachable, and the other arm is home (shared-workspace interlock).
- **Low-level policy** (`cupstack/skill_stack.py`): `gpt-6-luna` Decisions call that picks
  among grounded skill instances plus `wait`/`home`/`release`/`raise`. It chooses the cup,
  arm and slot; nothing about order or arm assignment is fixed.

Tasks (`cupstack/task.py`): `pyramid3` (original, unchanged), `pyramid3_small` (r = 3 cm,
h = 7 cm), `pyramid3_mixed` (standard base, small top: size must match slot) and
`pyramid6` (3 + 2 + 1).

```sh
python -m cupstack.skill_agent --task pyramid3                       # author a library
python -m cupstack.skill_stack --task pyramid6 --skills results/skills/generated_pyramid3.json
python -m cupstack.experiments trial --task pyramid6 --condition transfer
python -m cupstack.experiments summary
```

**Live results** (`results/generalization/`, one trial per cell, pad gripper):

| task | condition | success | decisions | sim time (s) | max error (mm) | median API (s) | mean p_choice |
|---|---|---|---|---|---|---|---|
| pyramid3 | fixed_plan | yes | 29 | 30.7 | 1.2 | 0.186 | 0.928 |
| pyramid3 | handwritten | yes | 6 | 29.9 | 0.7 | 0.267 | 0.94 |
| pyramid3 | generated | yes | 3 | 27.5 | 0.9 | 0.162 | 0.793 |
| pyramid3_small | fixed_plan | yes | 27 | 30.7 | 0.8 | 0.187 | 0.976 |
| pyramid3_small | handwritten | yes | 6 | 30.1 | 0.3 | 0.197 | 0.958 |
| pyramid3_small | generated | yes | 3 | 27.4 | 1.2 | 0.188 | 0.86 |
| pyramid3_small | transfer | yes | 3 | 27.5 | 1.2 | 0.37 | 0.823 |
| pyramid3_mixed | fixed_plan | yes | 30 | 30.8 | 0.8 | 0.181 | 0.905 |
| pyramid3_mixed | handwritten | yes | 7 | 30.4 | 0.4 | 0.169 | 0.871 |
| pyramid3_mixed | generated | yes | 3 | 27.4 | 0.8 | 0.162 | 0.937 |
| pyramid3_mixed | transfer | yes | 3 | 26.9 | 0.9 | 0.197 | 0.963 |
| pyramid6 | fixed_plan | yes | 55 | 57.3 | 1.1 | 0.191 | 0.965 |
| pyramid6 | handwritten | yes | 12 | 56.2 | 1.7 | 0.176 | 0.932 |
| pyramid6 | generated | yes | 6 | 52.1 | 0.9 | 0.185 | 0.818 |
| pyramid6 | transfer | yes | 6 | 50.3 | 0.9 | 0.228 | 0.858 |

Conditions: `fixed_plan` = original task-specific primitives with fixed order/arms;
`handwritten` = human pick/place skills; `generated` = LLM-authored skills for that task;
`transfer` = the library authored once for `pyramid3`, reused unchanged. The LLM chose a
single guarded pick-and-place skill (one decision per cup); for the mixed task it also added
a `place_held` recovery skill. All 15 trials succeeded with max error <= 1.7 mm. This is one
trial per cell, not a reliability or calibration study.

Physics changes needed for the new tasks (the original `pyramid3` keeps the stock gripper):
- **Pad gripper**: the stock WSG touches through four 1 mm spheres per finger; on a cylinder
  only one touches, so a pinched cup pivots freely and swung about +-30 deg on long carries.
  `gripper="pad"` removes the spheres and makes the finger boxes rigid-hydroelastic
  (tilt < 2 deg).
- **IK jump limit**: Cartesian paths reject waypoint solutions that change any joint by more
  than 0.8 rad (a re-seeded IK solve could switch branches and whip the arm).
- Slot occupancy requires the cup to be upright; `pyramid6` uses 4 cm base gaps.

### Progress Update 4: paired latency / cost comparison (Nov 25)

The claim this is set up to test: **the hierarchical skills policy matches the agent-only
baselines on success at a fraction of the model latency and cost.** Success alone cannot
separate them (the baselines already reach 92-96%), so success is reported with confidence
intervals as a non-inferiority check, and latency and cost carry the argument.

What is controlled (`cupstack/compare.py`):
- **Same per-step model everywhere.** The agent baselines now default to `gpt-6-luna`, the
  model the Decisions policy uses. The 50 earlier baseline runs in `results/agent_baseline/`
  used `gpt-6-sol` and are kept as a reference, not as the comparison.
- **Same scenes, paired by seed.** `task.randomize_starts` moves every cup up to 5 cm in x and y
  from its nominal start, deterministically from (task, seed). Draws are rejected if cups
  crowd each other or a slot, or if the plan arm cannot reach the grasp and transit poses (real
  IK, other arm home). Seed `i` is the same scene for every condition.
- **Interleaved order.** Seed 0 runs every condition, then seed 1, ..., so API latency drift
  over a session affects all conditions alike. Finished episodes are skipped on rerun.
- **One-time authoring counted separately.** The skill library is authored once (`gpt-6-sol`);
  its tokens and latency are reported and amortised as a break-even episode count.
- **Matched metrics.** Per call: latency (p50/p95). Per episode: model calls, API time, time to
  first call, robot motion time, estimated episode time (motion + API time, since the sim pauses
  during calls and real hardware would wait), fraction of the episode spent waiting, tokens.
  Decisions calls now log `usage` when the API returns it; if it does not, token columns show
  `0/n reported` rather than zeros.
- **Statistics.** Wilson 95% CIs on success; exact McNemar on paired successes; per-seed
  baseline/skills time ratios with bootstrap 95% CIs on the median; exact sign test on which
  policy was faster.

```sh
python -m cupstack.compare preflight                            # 2 tiny live calls: is luna OK on both endpoints?
python -m cupstack.compare seeds --task pyramid3 --seeds 0-24   # print the scenes (no API)
python -m cupstack.compare run --task pyramid3 --seeds 0-24     # 25 x {skills, agent_direct, agent_code}
python -m cupstack.compare run --task pyramid6 --seeds 0-24     # does the gap grow with task length?
python -m cupstack.compare summary [--prices prices.json]       # summary.md / summary.json / comparison.png
```

Optional `prices.json` (USD per 1M tokens, plus a flat per-call fee if the endpoint bills per call):
`{"gpt-6-luna": {"input": ..., "cached_input": ..., "output": ..., "per_call": ...}, "gpt-6-sol": {...}}`.
Dollar columns and the cost break-even appear only when prices are given.

Other options: `--hints author` gives the baselines the skill author's procedural advice
(fairness check); `--library generated` uses the library authored for that task instead of
the pyramid3 one; `--starts fixed` reproduces the original single start. Results go to
`results/comparison/<task>/`.

Observation noise (`--obs-noise`) and the confidence analysis were added afterwards; see
Results. Disturbances are still not covered.

## Results (Nov 25–26, 2026)

All runs are live (`gpt-6-luna` per step unless stated), 25 seeded random starts per
condition, interleaved by seed, pad gripper. Raw episodes: `results/comparison/<task>/`.
Tables: `results/comparison/<task>/summary.md`; failure modes: `results/comparison/failures.md`;
confidence: `results/confidence/`. Prices: `prices.json` (OpenAI Standard tier, checked
2026-11-25: gpt-6-luna $0.10 in / $0.01 cached / $0.125 cache write / $0.50 out per 1M tokens;
gpt-6-sol $2.00 / $0.20 / $2.50 / $10.00; Decisions bills luna input only, no output charge).
The 300 episodes cost $2.28 in model calls at those prices ($0.83 gpt-6-luna, $1.45 for the
50 gpt-6-sol reference episodes), against an estimate of $2.55 made before running.

### The two approaches

| | Hierarchical skills policy (ours) | Agent-only baselines |
|---|---|---|
| Who plans the motion | an LLM writes a skill library **once** (gpt-6-sol, 1 call) | the per-step model, every episode |
| What the per-step model does | picks one feasibility-filtered skill instance (Decisions API) | `direct`: emits ≤ 12 raw robot commands per call, re-called after each batch; `code`: writes a Python program against the raw commands, re-called if it ends early |
| Output per call | a choice + probabilities (no output tokens billed) | JSON commands / a program (output tokens billed) |
| Budgets | 60 decisions | `direct`: 30 calls; `code`: 4 programs |
| State | same privileged scene/state JSON for both | same |

### pyramid3 (3 cups)

| policy | model | success [95% CI] | calls | call p50 | model wait / ep | episode (motion + wait) | waiting | tokens / success | $ / success |
|---|---|---|---|---|---|---|---|---|---|
| **skills** | luna | **25/25** [0.87, 1.00] | 3 | **0.22 s** | **0.90 s** | **23.7 s** | 4% | **2,852** | **$0.00029** |
| agent_direct | luna | 22/25 [0.70, 0.96] | 7 | 6.03 s | 39.0 s | 76.3 s | 52% | 52,364 | $0.0101 |
| agent_code | luna | 24/25 [0.81, 0.99] | 1 | 12.9 s | 15.0 s | 48.1 s | 30% | 5,833 | $0.0017 |
| agent_direct, author hints | luna | 25/25 [0.87, 1.00] | 3 | 5.22 s | 15.5 s | 45.2 s | 34% | 9,649 | $0.0020 |
| agent_code, author hints | luna | 25/25 [0.87, 1.00] | 1 | 12.1 s | 12.4 s | 42.0 s | 30% | 4,377 | $0.0013 |
| agent_direct (reference) | sol | 25/25 [0.87, 1.00] | 3 | 4.29 s | 13.6 s | 51.6 s | 29% | 9,328 | $0.0372 |
| agent_code (reference) | sol | 25/25 [0.87, 1.00] | 1 | 8.91 s | 9.87 s | 54.9 s | 20% | 4,162 | $0.0209 |

Paired by seed (ratios are baseline ÷ skills per seed, then the median, bootstrap 95% CI;
McNemar exact on discordant successes; break-even = episodes for the one-time authoring call
to pay for itself):

| baseline | skills-only / baseline-only successes | McNemar p | model-wait ratio | episode-time ratio | skills faster | break-even: time / $ |
|---|---|---|---|---|---|---|
| direct, luna | 3 / 0 | 0.25 | **51×** [35, 114] | 3.25× [2.98, 6.64] | 25/25 | 0.26 / 3.6 |
| code, luna | 1 / 0 | 1.00 | **18×** [15, 24] | 2.03× [1.94, 2.11] | 25/25 | 0.70 / 17.0 |
| direct + hints, luna | 0 / 0 | 1.00 | 18× [15, 24] | 1.89× [1.85, 1.99] | 25/25 | 0.68 / 9.5 |
| code + hints, luna | 0 / 0 | 1.00 | 14× [12, 19] | 1.78× [1.74, 1.93] | 25/25 | 0.86 / 18.0 |
| direct, sol | 0 / 0 | 1.00 | 16× [14, 21] | 2.14× [2.02, 2.20] | 25/25 | 0.78 / 0.45 |
| code, sol | 0 / 0 | 1.00 | 13× [9, 15] | 2.31× [2.18, 2.46] | 25/25 | 1.10 / 0.94 |

Sign test on "skills spent less model time": 25/25 for every baseline, p = 6 × 10⁻⁸.

### pyramid6 (6 cups)

| policy | model | success [95% CI] | calls | call p50 | model wait / ep | episode | waiting | tokens / success | $ / success |
|---|---|---|---|---|---|---|---|---|---|
| **skills** | luna | **24/25** [0.81, 0.99] | 6 | **0.27 s** | **2.02 s** | **48.0 s** | 4% | **9,384** | **$0.0011** |
| agent_direct | luna | 22/25 [0.70, 0.96] | 14 | 6.10 s | 80.2 s | 161.5 s | 50% | 83,455 | $0.0152 |
| agent_code | luna | 17/25 [0.48, 0.83] | 2 | 18.4 s | 31.5 s | 91.9 s | 31% | 20,462 | $0.0058 |

| baseline | skills-only / baseline-only | McNemar p | model-wait ratio | episode-time ratio | skills faster | break-even: time / $ |
|---|---|---|---|---|---|---|
| direct, luna | 3 / 1 | 0.63 | **39×** [33, 57] | 3.35× [3.15, 3.99] | 25/25 | 0.13 / 1.5 |
| code, luna | **8 / 1** | **0.039** | 19× [11, 27] | 1.91× [1.76, 2.36] | 25/25 | 0.33 / 10.3 |

From 3 to 6 cups the skills policy's model wait goes 0.90 → 2.0 s per episode; agent_direct's
goes 39 → 80 s and agent_code's 15 → 32 s. On pyramid6 skills also succeeds more often than
agent_code (8 vs 1 discordant seeds, McNemar p = 0.039); against agent_direct the difference
is not significant.

**One-time authoring** (the pyramid3 library, reused unchanged on pyramid6): 1 gpt-6-sol call,
9.9 s, 2,284 input (2,281 of them cache writes) / 992 output tokens, **$0.0156**. In model time
it pays for itself within about one episode against every baseline; in dollars after 0.45–18
episodes (fastest against the sol rows, slowest against hinted luna agent_code).

### Failure modes (from the decision logs, `cupstack/failures.py`)

Each failed episode is classified from its last recorded state snapshot (the skills policy's
observation, or the state in the baseline's last prompt), its true final slot errors, its
refused commands and its stop reason.

| task / condition | failed / episodes | tilted on stack | knocked over | released off target | noise misread a placed cup | motion refused (IK), never recovered | budget, no physical fault |
|---|---|---|---|---|---|---|---|
| pyramid3 / skills | 0 / 25 | 0 | 0 | 0 | – | 0 | 0 |
| pyramid3 / agent_direct | 3 / 25 | 1 | 1 | 0 | – | 1 | 0 |
| pyramid3 / agent_code | 1 / 25 | 0 | 0 | 0 | – | 1 | 0 |
| pyramid3 / hinted and sol baselines (4 groups) | 0 / 100 | 0 | 0 | 0 | – | 0 | 0 |
| pyramid6 / skills | 1 / 25 | 0 | 0 | 0 | – | 1 | 0 |
| pyramid6 / agent_direct | 3 / 25 | 0 | 2 | 0 | – | 1 | 0 |
| pyramid6 / agent_code | 8 / 25 | 0 | 0 | 0 | – | 8 | 0 |
| pyramid3 / skills, 5 mm noise | 0 / 25 | 0 | 0 | 0 | 0 | 0 | 0 |
| pyramid3 / agent_direct, 5 mm noise | 1 / 25 | 0 | 1 | 0 | 0 | 0 | 0 |
| pyramid3 / agent_code, 5 mm noise | 1 / 25 | 0 | 0 | 0 | 0 | 1 | 0 |
| pyramid3 / skills, 10 mm noise | 4 / 25 | 1 | 0 | 0 | 2 | 1 | 0 |
| pyramid3 / agent_direct, 10 mm noise | 6 / 25 | 0 | 5 | 1 | 0 | 0 | 0 |
| pyramid3 / agent_code, 10 mm noise | 12 / 25 | 0 | 5 | 3 | 1 | 1 | 2 |

How they ended: agent_code always by exhausting its 4 programs, typically while holding a cup
after 4–10 IK-refused moves; agent_direct by its 30-call budget, except pyramid6 seed 18, which
knocked a cup off the table (the simulator ejected it) and then declared the task done. The
one noise-free skills failure (pyramid6 seed 14) is an IK-infeasible straight rise after
grasping. Of the 10 mm noise failures, one is a Decisions refusal (the replayed request is
refused again), and two are cases where noise made a correctly placed cup look out of its slot.
One 10 mm episode first crashed on a harness bug (only one option left; the Decisions API
rejects one-choice questions); it was fixed (a lone option is taken without a model call) and
that episode rerun.

### Observation noise and confidence (secondary)

Seeded Gaussian noise on each cup's estimated x and y, redrawn at every observation and used
for decisions, feasibility checks and motion targets (`--obs-noise`; success is judged on true
poses). For the skills policy it perturbs the World estimate; for the baselines, the state
`get_state` returns (what the agent sees and computes targets from). pyramid3, gpt-6-luna,
25 seeds per policy and noise level.

| policy | no noise | 5 mm | 10 mm | model wait / ep at 10 mm | $ / success at 10 mm |
|---|---|---|---|---|---|
| **skills** | 25/25 [0.87, 1.00] | **25/25** [0.87, 1.00] | **21/25** [0.65, 0.94] | **0.90 s** | **$0.00039** |
| agent_direct | 22/25 [0.70, 0.96] | 24/25 [0.80, 0.99] | 19/25 [0.57, 0.89] | 38.5 s | $0.0107 |
| agent_code | 24/25 [0.81, 0.99] | 24/25 [0.80, 0.99] | 13/25 [0.34, 0.70] | 45.8 s | $0.0079 |

| paired vs skills, same noise and seeds | seeds | skills-only / baseline-only | McNemar p | model-wait ratio | episode-time ratio |
|---|---|---|---|---|---|
| direct, 5 mm | 25 | 1 / 0 | 1.00 | 34× [29, 50] | 3.1× |
| code, 5 mm | 25 | 1 / 0 | 1.00 | 22× [17, 27] | 2.2× |
| direct, 10 mm | 25 | 6 / 4 | 0.75 | 38× [31, 87] | 3.3× |
| code, 10 mm | 25 | **10 / 2** | **0.039** | 45× [28, 73] | 3.0× |

5 mm costs no policy more than one episode. At 10 mm every policy degrades: skills to 21/25,
agent_direct to 19/25 (not significantly different), and agent_code to 13/25, significantly
worse than skills (McNemar p = 0.039). Most baseline failures under noise are cups knocked
over or released off target (14 of 18 at 10 mm); the skills policy's are mostly a correctly
placed cup that noise made look out of its slot. Noise does not slow the skills policy (0.90 s
of model wait at every level), while agent_code's wait triples at 10 mm (15 → 46 s) as it
rewrites failed programs. Skills was faster on every paired seed at both noise levels.

Does confidence predict failure? **Inconclusive.** No condition reaches the 5-failure threshold
set in advance: 0 failures noise-free and at 5 mm; at 10 mm, 4 failed episodes but only 2
failed actions. The numbers are recorded in `results/confidence/pyramid3.md` but are not
evidence (10 mm, action level: AUROC 0.87 [0.71, 1.0] for both `p_choice` and `api_confidence`,
from 2 failures; episode level, mean `p_choice`: 0.68 [0.29, 1.0]).

What does hold across 234 decisions: **`p_choice` is under-confident.** Its mean is ≈ 0.79
while almost every chosen action executes (ECE 0.21 noise-free and at 5 mm, 0.24 at 10 mm;
reliability diagram: `results/confidence/pyramid3_reliability.png`). So it can't be read as a
success probability.

### What supports the claim, and what doesn't

- **Supported:** skills spends 13–51× less time waiting on the model (pyramid3) and 19–39×
  less (pyramid6) than every baseline, faster on every paired seed; episodes are 1.8–3.4×
  shorter; cost per success is 4–35× lower than the luna baselines and 70–130× lower than sol.
  The gap widens with task length.
- **Success is non-inferior, not superior, on pyramid3:** no difference is significant there;
  the smallest McNemar p is 0.25.
- **Against it, or limiting it:** with the skill author's hints, the luna baselines reach 25/25
  on pyramid3, so much of their unhinted failure is missing procedural knowledge rather than
  the per-step model. gpt-6-sol is the strongest and fastest baseline (25/25, 9.9–13.6 s wait);
  the latency gap holds against it (13–16×) but is the narrowest. Against hinted luna
  agent_code, authoring takes about 18 episodes to pay back in dollars. And 10 mm noise drops
  skills to 21/25; against agent_direct (19/25) that difference is not significant, only
  against agent_code (13/25, p = 0.039).

### Threats to validity

- **Simulation only.** Drake physics with exact observations except in the noise runs; no
  perception, no real hardware, no disturbances. One sim blow-up (an ejected cup) appears in
  the baseline logs.
- **One library, one author model.** A single library (authored once by gpt-6-sol for
  pyramid3) is used everywhere; authoring variance is not measured.
- **Privileged state for both policies.** Both read exact cup poses, slot occupancy and
  holding flags from the simulator.
- **Latency measured from our network,** in one session, interleaved by seed to share drift.
  Episode time adds API time to simulated motion time, assuming the robot waits for each call.
- **Small samples.** 25 seeds per condition; Wilson CIs are wide (for 25/25 the lower bound is
  0.87). The skills policy's failure rate is not well estimated.
- **Budgets shape baseline failures.** Most baseline failures end at the call or program
  budget; larger budgets would trade success against more latency and cost.
- **Noise model.** Independent Gaussian xy noise per observation; real perception errors are
  correlated and biased.

Figures: `results/comparison/pyramid3/comparison.png`, `results/comparison/pyramid6/comparison.png`,
`results/confidence/pyramid3_reliability.png`.

![pyramid3](results/comparison/pyramid3/comparison.png)
![pyramid6](results/comparison/pyramid6/comparison.png)
![reliability](results/confidence/pyramid3_reliability.png)
