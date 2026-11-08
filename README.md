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
