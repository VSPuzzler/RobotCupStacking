# Confidence-aware decision-making for dual-arm cup stacking — final report

Vineet Saravanan, Akshar Cowlagi, Ishaan Vohra · 6.4210 Robotic Manipulation

**Status of the evidence.** Everything below is from a small pilot-scale study (2 real-model runs per condition).
It demonstrates a working system and gives honest first numbers; it does **not** establish that confidence-aware
control helps. Read the limitations section before quoting any number.

## 1. What was built
* **Simulation (Drake):** two KUKA iiwa7 arms + Schunk WSG-50 grippers, table, three cylinder "cups" (solid, r 4 cm, h 9 cm),
  inverse-dynamics arm control, collision-aware IK (self / arm-arm / table), Cartesian + joint trajectories.
* **Primitive library:** `approach_pick, center_over_cup, lower_to_grasp, close_gripper, lift_12cm, transport_to_place,
  lower_to_place, release, retreat_and_park, align_{x,y}_{±}_5mm, lower_10mm, lift_10mm, reobserve`. A feasibility filter
  (preconditions + IK dry-run) removes unexecutable options each step (11–16 offered).
* **Decision layer:** `HttpDecisionClient` calls the OpenAI **Decisions API** (`POST /v1/decisions`, model `gpt-6-luna`).
  The schema was determined by probing the live endpoint (it differs from the proposal's prose): message-array `input`;
  per-question `instructions` + `choices:[{value,description}]`; reply `answers[{choice, probabilities[], confidence}]`.
  Per call: ~0.3 s median latency, ~0 output tokens, ~400–570 input tokens. A rule-based `HeuristicDecisionClient`
  (same observation, no network) serves as a non-LLM closed-loop baseline and for free debugging.
* **Closed loop** (`model_driven_stack.py`): sense → options → decision → execute → repeat, per sub-task (arm and slot assigned
  deterministically). Every decision is logged (chosen option, `p_choice`, API confidence, latency, tokens, ground truth).
* **Perception noise (synthetic, our assumption):** the cup-pose reading has σ = 1 mm + k·d (d = hand–cup distance), k = 0.03,
  independent per reading; hand pose is exact; ground truth is kept for evaluation. Averaging n readings divides σ by √n.
* **Conditions** (how far a motion primitive may travel before re-observing): `coarse` (no limit), `fixed` (15 cm),
  `matched` (10 cm; intended observation-count control), `conf` (step by `p_choice` tier: ≥0.65 unlimited, 0.33–0.65 15 cm,
  <0.33 5 cm; thresholds = terciles of one pilot run on seed 2, which is excluded from evaluation), `conf_corr` (as `conf`
  plus 4-reading averaging before low-confidence moves).
* **Safeguards:** hard API caps per run, stuck-loop abort (12 identical options), early abort after 3 failed primitives.

## 2. Results (noise k = 0.03; randomized reachable cup starts; success = all cups within 2 cm of slot, stable 3 s)
Like-for-like on seeds 1 and 3 (the only seeds every method ran):

| method | runs | success | decisions | input tok/run | top-cup err (mm, clipped 250) |
|---|---|---|---|---|---|
| scripted open-loop (no feedback) | 2 | 0/2 | 0 | 0 | 168.2 |
| rule-based closed loop, coarse | 2 | 2/2 | 37.5 | 0 | 12.0 |
| rule-based closed loop, matched | 2 | 0/2 | 60.0 | 0 | 242.1 |
| rule-based closed loop, fixed | 2 | 1/2 | 39.0 | 0 | 128.2 |
| gpt-6-luna, coarse | 2 | 2/2 | 30.5 | 14,688 | 6.2 |
| gpt-6-luna, fixed | 2 | 1/2 | 54.5 | 26,363 | 39.6 |
| gpt-6-luna, conf | 2 | 1/2 | 47.5 | 22,972 | 125.8 |
| gpt-6-luna, conf_corr | 2 | 0/2 | 45.5 | 22,193 | 242.1 |

Full tables incl. seed 4 for the non-API baselines: `results/summary.md`; figures: `results/figures/`.

**Findings**
1. *The real decision model can drive the primitives to completion.* With exact poses and fixed starts it built the pyramid
   3/3 times (identical runs; model and sim are deterministic there) and with noise and random starts it succeeded in 4/8 runs.
2. *Closing the loop helps over open loop under noise* (scripted open-loop 0/2 on these seeds, 1/3 on seeds 1,3,4;
   closed-loop coarse 2/2) — but n is tiny.
3. *No evidence that confidence-scaled stepping helps.* `conf` and `conf_corr` did not beat `coarse`; finer stepping
   costs 50–80% more decisions/tokens and, within a fixed decision budget, gave more chances for the top-cup placement to fail.
   With 2 runs per cell this is "no detectable benefit", not "it hurts".
4. *Failures concentrate at the top cup* (narrow 2 cm support strips); several runs ended with a cup toppled, and 2/8 real-model runs
   had a cup ejected by a violent simulator contact (counted as failures; errors clipped at 250 mm in means).
5. *Confidence is weakly informative.* Over 98 checkable "critical" decisions (grasp / lower-onto-slot / release): success rate by
   `p_choice` bin <0.6: 68% (n=57), 0.6–0.9: 78% (n=37), ≥0.9: 100% (n=4); AUROC 0.64 for `p_choice` and 0.64 for the API
   confidence (Brier 0.226 / 0.250). At sub-task level, min `p_choice` separates success from failure better (AUROC 0.91) but on only 22
   sub-tasks. The model is rarely very confident (median `p_choice` ≈ 0.45 in the tuning pilot), so thresholds must be tuned per prompt.
6. *Latency is not the bottleneck.* Median 0.30 s, p95 0.52–0.62 s per decision; ~45 decisions ≈ 14 s of API time per pyramid versus ~40–46 s
   of simulated motion. Decisions occur at primitive boundaries (≈1 per simulated second). Text-only vs multimodal was **not** measured
   (image-input request shape not probed).
7. *A physical modelling issue mattered more than any decision-policy choice.* Early random-layout failures traced to the held cup swinging about
   the finger pinch axis (tilts of 20–90°). Grasping at cup-centre height and moving slower brought first-cup errors to 1.6–3 mm on four layouts.
   The Update 1/2 numbers in the README predate this fix.

## 3. Baseline comparison and the π₀.₅ question
* **Done:** open-loop scripted (no feedback), rule-based closed loop (no LLM), and the LLM decision loop, on identical seeds/noise (table above);
  plus the fixed-step vs confidence-aware comparison the proposal centres on.
* **Not done: π₀.₅ (OpenPI).** The proposal made this conditional on feasibility; it is not feasible in this environment and I did not fabricate
  numbers. Checked: no GPU (4 CPU cores, 15 GB RAM); the OpenPI code is only on GitHub, which is blocked here (PyPI `openpi` is a reserved
  placeholder; Hugging Face is blocked too); the public checkpoint bucket (`gs://openpi-assets`, e.g. `pi05_libero`) *is* reachable. A π₀.₅ run would also
  be on a LIBERO-style single-arm benchmark, not this task, so it could not be a controlled comparison. To do it: a GPU machine with the OpenPI repo,
  the `pi05_libero` checkpoint and LIBERO installed; report success + latency there next to this system's numbers, as the proposal specifies.

## 4. Limitations (important)
* n = 2 per real-model condition (seeds 1 and 3); seed 4 and the `matched` real-model control were not run because of a token ceiling; results are not statistically meaningful.
* Confidence thresholds were tuned on one pilot run (seed 2) — excluded from evaluation, but a single run.
* Perception noise is a synthetic assumption; hand pose is exact; termination of a sub-task uses ground truth (oracle), not a perception-based check.
* Targets for the top cup are nominal slot positions, not the observed base-cup positions.
* The rule-based baseline is a hand-written policy with constant fake confidence, so it cannot test confidence-aware conditions.
* Simulator artifacts: hydroelastic contact can eject cups at high speed; cups are solid cylinders (no nesting); the pyramid is geometrically fragile.
* Model and sim are deterministic at fixed seeds, so repeated runs are replicates, not independent samples.
* Multimodal input, disturbance recovery, model-selected arm assignment and the six-cup pyramid were not attempted.

## 5. Spend
≈ 0.58 M input tokens and 0 output tokens in total across all real-model runs: 172k main batch, 309k an earlier batch that failed because of
a design bug (archived in `results/archive/v1_gpt6luna_flawed/`), 39k threshold-tuning pilot, ~60k earlier nominal-start runs. Roughly half was waste from that bug —
my error (no single-run sanity check first).

## 6. Reproduce
```
pip install -r requirements.txt
python -m pytest -q                                                     # ~2 min
python -m cupstack.scripted_stack --seed 1 --noise 0.03                 # open-loop baseline
python -m cupstack.experiments --client heuristic --conditions coarse fixed matched --seeds 1 3 4 --noise 0.03 --out results/exp_heuristic
DECISIONS_API_KEY=... python -m cupstack.experiments --client http --conditions coarse fixed conf conf_corr --seeds 1 3 --noise 0.03 --out results/exp_gpt6luna --token-ceiling 120000
python -m cupstack.analysis --dirs results/exp_gpt6luna:gpt-6-luna results/exp_heuristic:heuristic --scripted results/exp_scripted
```
