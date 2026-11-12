# Extension experiments

## Multimodal: text-only vs text + rendered image

| condition | success | 95% Wilson | decisions/run | input tok/call | latency med / p95 (s) |
|---|---|---|---|---|---|
| text + image | 7/12 = 58% | [32%, 81%] | 32.2 | 572 | 0.338 / 0.627 |
| text only | 5/12 = 42% | [19%, 68%] | 39.4 | 481 | 0.293 / 0.543 |

Paired on 12 seeds: text + image-only successes 4, text only-only 2, exact McNemar p = 0.688.

## Disturbance recovery (ungrasped cup shifted 4 cm after the first approach)

| condition | success | 95% Wilson | decisions/run | input tok/call | latency med / p95 (s) |
|---|---|---|---|---|---|
| disturbed (each cup shifted 4 cm once) | 8/12 = 67% | [39%, 86%] | 39.2 | 485 | 0.307 / 0.512 |
| undisturbed | 5/12 = 42% | [19%, 68%] | 39.4 | 481 | 0.293 / 0.543 |

Paired on 12 seeds: disturbed (each cup shifted 4 cm once)-only successes 4, undisturbed-only 1, exact McNemar p = 0.375.

Disturbance events: 31 (up to 3 per run). Sub-task completed after its cup was shifted: 27/31 = 87%.

## Model-selected arm assignment

| condition | success | 95% Wilson | decisions/run | input tok/call | latency med / p95 (s) |
|---|---|---|---|---|---|
| model chooses arm+cup | 5/12 = 42% | [19%, 68%] | 39.5 | 478 | 0.311 / 0.558 |
| fixed assignment | 5/12 = 42% | [19%, 68%] | 39.4 | 481 | 0.293 / 0.543 |

Paired on 12 seeds: model chooses arm+cup-only successes 0, fixed assignment-only 0, exact McNemar p = 1.000.

Assignment steps: 29 (17 forced because only one arm could reach, no API call; 12 real choices). Among real choices: chose the default arm for the cup 12/12 = 100%; median p_choice 1.00; median candidates offered 2; call latency median 0.564 s. Order is free: first cup picked was not the default first cup in 4/12 runs.

## Six-cup (3-2-1) pyramid

Real model, noise k = 0.03, coarse policy, 8 layouts (seeds [1, 2, 3, 4, 5, 6, 7, 8]): full success 3/8 = 38% (Wilson [14%, 69%]); cups within 2 cm: mean 3.9/6 (distribution [2, 2, 3, 3, 3, 6, 6, 6]); decisions/run 64.5; input tokens/run 31493; latency median 0.326 s.

Rule-based closed loop, same layouts and noise (8 runs): success 3/8; cups ok mean 3.2/6.
