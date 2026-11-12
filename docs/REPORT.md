# Confidence-aware decision-making for dual-arm cup stacking — final report

Vineet Saravanan, Akshar Cowlagi, Ishaan Vohra · 6.4210 Robotic Manipulation

**Scope.** Main study (125 real-model runs) plus four extensions (multimodal input, disturbance recovery, model-selected arm assignment, six-cup pyramid). The π₀.₅ comparison could not be run in this environment (see §5).

**Bottom line.** A real language-model decision API (`gpt-6-luna`, OpenAI Decisions API) can choose manipulation primitives
for a two-arm Drake cup-stacking task under perception noise, and that closed loop is far more reliable than open-loop scripting
(56% vs 8% success, paired p = 0.0005). The model's confidence scores carry real but modest information about whether a
decision physically succeeds (AUROC ≈ 0.64). **Confidence-aware step scaling did not produce a measurable reliability gain over
simpler policies**: with 25 runs per condition no pairwise difference among the five step policies is statistically significant.

## 1. What was built
* **Simulation (Drake):** two KUKA iiwa7 arms + Schunk WSG-50 grippers, table, three cylinder "cups" (solid, r 4 cm, h 9 cm),
  inverse-dynamics arm control, collision-aware IK (self / arm-arm / table), Cartesian + joint trajectories.
* **Primitive library:** `approach_pick, center_over_cup, lower_to_grasp, close_gripper, lift_12cm, transport_to_place,
  lower_to_place, release, retreat_and_park, align_{x,y}_{±}_5mm, lower_10mm, lift_10mm, reobserve`. A feasibility filter
  (preconditions + IK dry-run) removes unexecutable options each step (11–16 offered).
* **Decision layer:** `HttpDecisionClient` calls the OpenAI **Decisions API** (`POST /v1/decisions`, model `gpt-6-luna`).
  The schema was determined by probing the live endpoint (it differs from the proposal's prose): message-array `input`;
  per-question `instructions` + `choices:[{value,description}]`; reply `answers[{choice, probabilities[], confidence}]`.
  Per call: ~0.30 s median latency, 0 output tokens, ~400–570 input tokens. A rule-based `HeuristicDecisionClient`
  (same observation, no network, constant fake confidence) is a non-LLM closed-loop baseline and a free debugging tool.
* **Closed loop** (`model_driven_stack.py`): sense → options → decision → execute → repeat, per sub-task (arm and slot assigned
  deterministically). Every decision is logged (chosen option, `p_choice`, API confidence, latency, tokens, ground truth).
* **Perception noise (synthetic, our assumption):** the cup-pose reading has σ = 1 mm + k·d (d = hand–cup distance), k = 0.03,
  independent per reading; hand pose is exact; ground truth is kept for evaluation. Averaging n readings divides σ by √n.
* **Step policies** (how far a motion primitive may travel before the loop re-observes):
  `coarse` (no limit), `fixed` (15 cm), `matched` (10 cm; observation-count control), `conf` (step by `p_choice` tier:
  ≥0.65 unlimited, 0.33–0.65 15 cm, <0.33 5 cm; thresholds = terciles of one pilot run on seed 2, excluded from evaluation),
  `conf_corr` (as `conf` plus 4-reading averaging before low-confidence moves).
* **Safeguards:** hard API caps per run, stuck-loop abort (12 identical options), early abort after 3 failed primitives.

## 2. Experiment
25 paired layouts (seeds 1, 3, 4, 5–26; each seed = one random reachable cup layout + one noise stream shared by every method).
Success = all three cups within 2 cm of their slots and stable for 3 s. Real-model runs: 5 conditions × 25 = 125 runs.
Baselines on the same 25 seeds and noise: scripted open-loop (pick positions from one noisy reading, no feedback) and the rule-based closed loop.

| method | success | 95% CI | decisions | input tok/run |
|---|---|---|---|---|
| scripted open-loop (no feedback) | 2/25 = 8% | [2%, 25%] | 0 | 0 |
| rule-based closed loop, coarse | 9/25 = 36% | [20%, 55%] | 36.0 | 0 |
| rule-based closed loop, matched | 8/25 = 32% | [17%, 52%] | 62.1 | 0 |
| rule-based closed loop, fixed | 15/25 = 60% | [41%, 77%] | 49.0 | 0 |
| **gpt-6-luna, coarse** | 14/25 = 56% | [37%, 73%] | 36.6 | 17,723 |
| **gpt-6-luna, conf_corr** | 14/25 = 56% | [37%, 73%] | 38.5 | 18,665 |
| **gpt-6-luna, conf** | 11/25 = 44% | [27%, 63%] | 43.5 | 21,209 |
| **gpt-6-luna, fixed** | 9/25 = 36% | [20%, 55%] | 49.1 | 23,692 |
| **gpt-6-luna, matched** | 8/25 = 32% | [17%, 52%] | 51.8 | 25,180 |

Wilson intervals; full tables, per-condition error/latency columns and all paired tests in `results/summary.md`; figures in `results/figures/`.

## 3. Results — the three evaluation questions in the proposal

**(1) Does confidence predict physical success?  Yes, modestly.** Over 1,270 checkable "critical" decisions (grasp / lower-onto-slot /
release; base success 69.8%): success rises monotonically with the chosen-option probability — **<0.6: 64% (n=802), 0.6–0.9: 79% (n=427), ≥0.9: 95% (n=41)**.
AUROC 0.644 (bootstrap-by-run 95% CI 0.60–0.69) for `p_choice` and 0.639 (0.60–0.68) for the API's separate confidence score; Brier 0.231 / 0.254.
The two signals are about equally informative. At sub-task level, the minimum `p_choice` separates success from failure with AUROC 0.74 (315 sub-tasks, not independent).
The model is rarely very confident (37% of critical decisions have `p_choice` ≥ 0.6, only 3% ≥ 0.9), so thresholds must be tuned to the prompt. Reliability plot: `results/figures/calibration_gpt-6-luna.png`.

**(2) Does confidence-aware control improve reliability?  No measurable effect.** Among the real-model step policies, success was coarse 56%, conf_corr 56%, conf 44%,
fixed 36%, matched 32%. No pairwise difference is significant (exact paired McNemar, all p ≥ 0.146; the closest, coarse vs matched, p = 0.15). In particular
the proposal's key contrast, **conf vs fixed: 11/25 vs 9/25, p = 0.77**, and conf vs the observation-matched control: 11/25 vs 8/25, p = 0.58. Confidence-scaled stepping
used fewer decisions than fixed stepping (43.5 vs 49.1) at no detectable cost in success, but also no detectable benefit; the simplest policy (one-shot moves, fewest decisions) was
as good as or better than any step-limited one. The study can only detect large gaps: with n = 25 a difference needs to be roughly 40 percentage points to be reliably detected, and the observed
gaps between conditions are ≤ 24 points. These data cannot rule out a modest benefit (or harm) of confidence-scaled stepping.
Failed runs used more decisions (48.4 vs 38.3 on average), but that is probably retries after failure, not a cause.

**(3) Is inference fast enough?  Yes.** Median 0.30 s and p95 0.62–0.75 s per decision across conditions; 37–52 decisions ≈ 11–16 s of API time per pyramid versus
33–40 s of simulated motion; decisions happen at primitive boundaries (≈1 per simulated second), not in the servo loop. Text-only vs multimodal was **not** measured (the image-input request shape was not probed).

**Closed loop vs open loop.** Every real-model condition had higher success than open-loop scripting on the paired seeds; four of five significantly (exact McNemar p: coarse 0.0005, conf_corr 0.002, conf 0.012, fixed 0.039), `matched` borderline (p = 0.07).
**Real model vs rule-based loop.** Comparable: best-vs-best 14/25 vs 15/25 (p = 1.0); fixed-vs-fixed 9/25 vs 15/25 (p = 0.11); coarse-vs-coarse 14/25 vs 9/25 (p = 0.27). Nothing in the data shows the language model outperforming a hand-written
policy on this task; its advantages (no hand-coded rules, a usable confidence signal) are qualitative here.

**Failure analysis.** 69 of 125 real-model runs failed: at the top-cup sub-task 28, first cup 22, right cup 16, and 3 reached "done" but ended out of tolerance. In 18 runs (14%) a cup was flung away by a violent simulator contact — a physics artifact
counted as failure; excluding those runs gives coarse 67%, conf_corr 74%, conf 55%, fixed 41%, matched 32%, which does not change any conclusion (table in `results/summary.md`).

**A note on small samples.** The first analysis (3 runs per condition) suggested "coarse 3/3 vs conf_corr 0/3" and "failures concentrate at the top cup". Both reversed or weakened at n = 25
(conf_corr 56%, failures spread across all three sub-tasks). Small-n differences in this study were noise.

**A physical modelling issue mattered more than any policy choice.** Early random-layout failures traced to the held cup swinging about the finger pinch axis (tilts of 20–90°). Grasping at cup-centre height
and moving slower brought first-cup errors to 1.6–3 mm on four layouts. The Update 1/2 numbers in the README predate this fix.

## 4. Extensions (all from the proposal except π₀.₅)
Small paired studies on the real model (coarse policy, noise k = 0.03); each compares against the existing text-only coarse runs on the same layouts and noise draws. Tables: `results/extensions.md`.

**Multimodal input (text-only vs text + rendered image).** A fixed 320×240 RGB camera (Drake `RenderEngineVtk`; needs EGL: `apt install libegl1 libgl1-mesa-dri`) is attached to every decision as an `input_image`.
12 paired layouts: success **7/12 (58%) with image vs 5/12 (42%) text-only**, paired p = 0.69 — no detectable difference. Cost: **+91 input tokens per call** (572 vs 481, +19%) and **+45 ms per call**
(median 0.338 vs 0.293 s, p95 0.63 vs 0.54 s; image rendering time on our side not included). The image is a ground-truth view and the model can only pick from discrete options, so it cannot turn pixels into coordinates.

**Disturbance recovery.** After the first approach to each cup, that (ungrasped) cup is shifted 4 cm once (3 shifts per run, 31 total). Success **8/12 (67%) disturbed vs 5/12 (42%) undisturbed**, p = 0.375, and **27 of 31 shifted-cup sub-tasks (87%) still completed**.
So recovery is robust; the higher disturbed success rate is not significant and should not be read as a benefit (shifts also moved some cups to easier spots).

**Model-selected arm assignment.** Before each sub-task the model chooses which arm picks which cup, among feasible (reachable, dependency-ready) pairs. 12 paired layouts: **5/12 vs 5/12** for fixed assignment (no seed differs, p = 1.0).
Of 29 assignment steps, 17 were forced (only one arm could reach, so nothing to decide — and the Decisions API needs ≥ 2 choices) and 12 were real choices; in all 12 the model picked the nearest feasible arm (median p = 1.0), and in 4/12 runs it started with a different cup than the default order.
Because reach decides most assignments, this task tests the capability only weakly; it would need cups reachable by both arms. (A first batch of 12 runs was invalid because of a bug with single-candidate steps and is archived in `results/archive/ext_assign_v1_bug/`.)

**Six-cup (3-2-1) pyramid.** 8 randomized layouts: full success **3/8 (38%, Wilson 14–69%)**, mean **3.9 of 6 cups** within 2 cm; ~65 decisions and ~31k input tokens per run. The scripted routine with exact poses builds it (all errors ≤ 8 mm), so it is physically feasible; the rule-based closed loop under the same noise also reaches **3/8 (3.2 of 6 cups)**.
The 5 failures stopped at the third base cup (2), the first middle-row cup (2) or the top cup (1); none involved a cup flung away.

## 5. Baseline comparison and the π₀.₅ question
* **Done:** open-loop scripted, rule-based closed loop, and the LLM decision loop, on identical seeds/noise with paired tests (above); plus the fixed-step vs confidence-aware vs observation-matched comparison the proposal centres on.
* **Not done: π₀.₅ (OpenPI).** The proposal made this conditional on feasibility; it is not feasible in this environment and no numbers were fabricated. Checked: no GPU (4 CPU cores, 15 GB RAM); the OpenPI code is only on GitHub, which is blocked here
  (PyPI `openpi` is a reserved placeholder; Hugging Face is unreachable); the public checkpoint bucket (`gs://openpi-assets`, e.g. `pi05_libero`) *is* reachable. A π₀.₅ run would also use a LIBERO-style single-arm benchmark, not this task,
  so it could not be a controlled comparison. To do it: a GPU machine with OpenPI, the `pi05_libero` checkpoint and LIBERO; report success + latency there next to this system's numbers, as the proposal specifies.

## 6. Limitations
* n = 25 per condition: adequate to see large effects (closed vs open loop, the confidence–success relation), underpowered for the subtle step-policy question.
* Confidence thresholds were tuned on one pilot run (seed 2, excluded from evaluation); other thresholds/prompts might behave differently. Prompt and options were also tuned on a handful of earlier runs.
* Perception noise is a synthetic assumption; the hand pose is exact; sub-task termination uses ground truth (oracle), not a perception-based check; top-cup targets are nominal slot positions, not observed base-cup positions.
* The rule-based baseline has constant fake confidence, so it cannot test confidence-aware conditions.
* Simulator artifacts (hydroelastic ejections in 14% of real-model runs); cups are solid cylinders (no nesting); the pyramid is geometrically fragile (2 cm support strips).
* The model and simulator are deterministic per seed; the 25 seeds are the independent samples, not repeated runs of one seed.
* Extension studies are small (12 paired layouts; 8 for six cups), use one setting each (4 cm shift; one camera pose; coarse policy) and are not powered to detect modest effects; the image is a ground-truth view; arm assignment is mostly determined by reach.

## 7. Spend
≈ 4.1 M input tokens and 0 output tokens in total across all real-model runs: 2.66 M for the 125-run main experiment; 0.93 M for the extension studies (image 221 k, disturbance 228 k, assignment 232 k, six-cup 252 k);
0.31 M for an earlier batch that failed because of a design bug (archived in `results/archive/v1_gpt6luna_flawed/`) and 0.11 M for an assignment batch invalidated by a bug (`results/archive/ext_assign_v1_bug/`);
39 k threshold-tuning pilot; 37 k earlier nominal-start runs (+ one unlogged run). About 10% went to the two buggy batches. Dollar cost depends on the account's per-token price (not visible here).

## 8. Reproduce
```
pip install -r requirements.txt
python -m pytest -q                                                     # ~2 min
python -m cupstack.scripted_stack --seed 1 --noise 0.03                 # open-loop baseline
python -m cupstack.experiments --client heuristic --conditions coarse fixed matched --seeds 1 3 4 $(seq 5 26) --noise 0.03 --out results/exp_heuristic
DECISIONS_API_KEY=... python -m cupstack.experiments --client http --conditions coarse fixed matched conf conf_corr --seeds 1 3 4 $(seq 5 26) --noise 0.03 --out results/exp_gpt6luna --token-ceiling 3000000
python -m cupstack.analysis --dirs results/exp_gpt6luna:gpt-6-luna results/exp_heuristic:rule-based --scripted results/exp_scripted
# extensions (add --image / --disturb 0.04 / --assign / --layout pyramid6 to the experiments command; then:)
python -m cupstack.ext_analysis
```
