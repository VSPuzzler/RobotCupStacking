# Confidence-Aware Decision-Making for Dual-Arm Robotic Cup Stacking
6.4210 Robotic Manipulation final project — Vineet Saravanan, Akshar Cowlagi, Ishaan Vohra

## Final status — see [`docs/REPORT.md`](docs/REPORT.md) and `results/summary.md`
Complete system + experiments (real `gpt-6-luna` Decisions API; 25 paired layouts × 5 step policies = 125 real-model runs, plus open-loop and rule-based baselines).
Headline: closed loop with the real model beats open-loop scripting (56% vs 8% success, paired p = 0.0005); the model's confidence is informative about physical success
(success 64% → 79% → 95% across `p_choice` bins, AUROC 0.64); **confidence-aware step scaling shows no measurable reliability gain over simpler policies** (no pairwise difference significant at n = 25);
latency is not a bottleneck (0.30 s median). Extensions (small paired studies, see report §4): images add ~19% tokens and ~45 ms per call with no detectable accuracy change; the loop recovered 87% of shifted cups; model-chosen arm assignment matched the fixed one; the six-cup pyramid succeeded 3/8 (same as the rule-based baseline). The π₀.₅ comparison could not be run here (no GPU, OpenPI blocked) — details in the report.
*Numbers in the Update 1/2 sections below predate the grasp-height/speed fix (cups swung in the grasp) and are kept as history.*

## Status: Progress Update 2 (Nov 13) — model-driven closed loop

The pyramid is now built by a **decision loop**: per sub-task (arm, cup, slot, assigned
deterministically) the loop observes the state, lists the *feasible* primitive options, asks a
decision client to pick one, executes it in Drake, and repeats until the sub-task is done.

```
python -m cupstack.model_driven_stack --client heuristic --log results/decisions.jsonl
DECISIONS_API_KEY=... python -m cupstack.model_driven_stack --client http --log results/decisions_http.jsonl
```

| file | role |
|---|---|
| `cupstack/decisions.py` | `DecisionClient` interface; `HttpDecisionClient` (POST /v1/decisions per the proposal); `HeuristicDecisionClient` (offline rule-based stand-in) |
| `cupstack/actions.py` | `ActionSpace`: structured observation, option set + feasibility filter (preconditions + IK dry-run), option → primitive execution |
| `cupstack/model_driven_stack.py` | the closed loop, JSONL decision log (chosen option, `p_choice`, API confidence, latency, outcome), summary |

**API status.** `HttpDecisionClient` talks to the real Decisions API (`POST /v1/decisions`, model
`gpt-6-luna`). The schema was found by probing the live endpoint: `input` is a message array;
each question needs `name`, `instructions`, `type: "choice"`, `choices: [{value, description}]`;
the reply has `answers[{name, choice, probabilities: [{value, probability}], confidence}]` plus
`usage`. The key is never in the repo or env: it is injected by the sandbox proxy (set
`DECISIONS_API_KEY=proxy-injected` as a placeholder locally, or a real key in your own shell).
Image input is not wired up yet (shape not probed).

**Token budget.** ~380 input / 0 output tokens per call (compact state + 11–16 options), ~25 calls
per pyramid. Every run has hard caps (60 calls / 80k tokens -> `BudgetExceeded` stops the run),
sub-tasks abort after 3 consecutive primitive failures, and per-call token usage is logged.
Develop and debug with `--client heuristic` (free); use `--client http` only for real runs.

**First real-model run** (`results/model_driven_gpt6luna_run1.json`, earlier longer prompt): left and right
base cups placed correctly (5.4 / 5.8 mm); the top cup was lowered and released while ~6 mm off its slot
and fell off, then the loop kept retrying (46 calls). API latency: median 0.39 s, p95 0.54 s.
The prompt was then tightened to mention the 3 mm alignment rule.

**Re-runs with the tightened prompt** (`results/*_gpt6luna_run{2,3,4}.*`): 3/3 succeeded, 25 decisions each,
0 invalid, 0 primitive failures; placement errors 5.4 / 5.5 / 7.0 mm (left base / right base / top);
12,435 input tokens and 0 output tokens per run (37k total); latency median ~0.30 s, p95 ~0.45 s.
The three runs are *identical* (same choices, same errors): the model and simulator are both
deterministic here, so they are replicates of one trajectory, not independent samples. Variance
has to come from randomized start positions (next step).

Option set (≈12–16 offered per decision after filtering): `approach_pick, lower_to_grasp,
close_gripper, lift_12cm, transport_to_place, lower_to_place, release, retreat_and_park,
align_{x,y}_{plus,minus}_5mm, lower_10mm, lift_10mm, reobserve`. Invalid or failed decisions
fall back to `reobserve`; each sub-task has a 30-decision budget.

Observation is cup-relative: while a cup is held, the carry target is corrected by the measured
in-hand offset and lowering is measured by cup height above the slot, so the loop corrects
grasp slip. Fixed starts, exact simulator poses (no noise yet).

### Result, heuristic client (`results/model_driven_heuristic.json`, log in `results/decisions_heuristic.jsonl`)
| cup | placement error | scripted (Update 1) |
|---|---|---|
| base-left | 4.5 mm | 4.8 mm |
| base-right | 5.7 mm | 5.5 mm |
| top | 4.1 mm | 10.5 mm |

22 decisions, 0 invalid, 0 primitive failures, ~30 s simulated; success criterion met (all cups
within 2 cm, stable 3 s). The top-cup improvement comes from one closed-loop correction
(`align_y_plus_5mm`) after the cup shifted in the grasp. Latency is ~0 for this client, so
API latency is still unmeasured.

## Earlier: Progress Update 1 (Nov 2) — dual-arm Drake sim, basic primitives, scripted cup placement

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

Success criterion from the proposal — every cup within 2 cm of its pyramid slot and
stationary 3 s after the last release — is met. ~30 s simulated time, ~1 min wall clock.

### Layout
| file | role |
|---|---|
| `cupstack/scene.py` | Plant/diagram: table, 2×(iiwa7 + WSG), cups, inverse-dynamics arm control, WSG position control, Meshcat |
| `cupstack/ik.py` | Collision-aware IK (self, arm–arm, arm–table via min-distance constraint), Cartesian paths, joint trajectories |
| `cupstack/executor.py` | `DualArmSim`: plays trajectories / gripper commands at 100 Hz, state queries (cup poses, finger width) |
| `cupstack/primitives.py` | Primitive library: `approach, move_delta, lower, lift, grasp, release, retreat, transport, park, reobserve`; each returns a `PrimitiveResult` (ok, sim time, info) |
| `cupstack/scripted_stack.py` | Scripted pyramid + success metrics |

### Modelling choices / known simplifications
- Cups are solid cylinders (r = 4 cm, h = 9 cm, 0.1 kg), compliant-hydroelastic, μ = 1. The top cup rests on the flat tops of two base cups spaced 10 cm apart (no nesting).
- Fingers pinch along world x for every grasp so the fingers never touch neighbouring cups.
- Cups are not in the IK collision model (only arms, hands, table); cup collisions are caught in simulation, not planning. The feasibility filter for the model-driven phase should add them.
- Observations are exact simulator poses (noise injection comes in a later milestone).
- The IK uses a retry ladder (looser tolerance, then re-seed from home) because SNOPT occasionally fails on a feasible waypoint.

### Next (Final Progress Update, Nov 30)
Verify the Decisions API schema and run the real model; confidence-aware step scaling vs fixed-step control; randomized starts; calibration analysis.
