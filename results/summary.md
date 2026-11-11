# Experiment summary

## gpt-6-luna  (15 closed-loop runs from `results/exp_gpt6luna`)

| condition | runs | success | collapsed | decisions | input tok/run | mean err (mm, clipped 250) | top-cup err (mm, clipped 250) | prim. fails | sim time (s) | lat med / p95 (s) | ejected cups |
|---|---|---|---|---|---|---|---|---|---|---|---|
| open_loop | 3 | 1/3 | 2 | 0 | 0 | 46.9 | 112.9 | 0 | 32.7 | – | 0 |
| coarse | 3 | 3/3 | 0 | 31.3 | 15083 | 5.9 | 4.9 | 0 | 41.5 | 0.29 / 0.60 | 0 |
| matched | 3 | 1/3 | 2 | 51 | 24840 | 118.2 | 170.2 | 0 | 33.5 | 0.28 / 0.47 | 0 |
| fixed | 3 | 1/3 | 2 | 52.7 | 25461 | 76.6 | 109.7 | 0 | 40.4 | 0.31 / 0.53 | 1 |
| conf | 3 | 2/3 | 1 | 45 | 21776 | 34.4 | 84.3 | 0 | 44.0 | 0.30 / 0.62 | 0 |
| conf_corr | 3 | 0/3 | 3 | 49.7 | 24296 | 117.4 | 197.1 | 0.3 | 51.2 | 0.29 / 0.61 | 1 |


### Calibration (689 decisions)

```json
{
 "n_decisions": 689,
 "p_choice": {
  "primitive_ok_rate": 0.9985486211901307,
  "critical_n": 172,
  "critical_success_rate": 0.6802325581395349,
  "critical_auroc": 0.628982128982129,
  "critical_brier": 0.23694767441860462,
  "bins": [
   {
    "range": "[0.0,0.6)",
    "n": 105,
    "success_rate": 0.6285714285714286,
    "mean_conf": 0.4084761904761905
   },
   {
    "range": "[0.6,0.9)",
    "n": 62,
    "success_rate": 0.7419354838709677,
    "mean_conf": 0.6946774193548387
   },
   {
    "range": "[0.9,1.0)",
    "n": 5,
    "success_rate": 1.0,
    "mean_conf": 0.944
   }
  ]
 },
 "api_confidence": {
  "primitive_ok_rate": 0.9985486211901307,
  "critical_n": 172,
  "critical_success_rate": 0.6802325581395349,
  "critical_auroc": 0.6256410256410256,
  "critical_brier": 0.25884069767441864,
  "bins": [
   {
    "range": "[0.0,0.6)",
    "n": 121,
    "success_rate": 0.6528925619834711,
    "mean_conf": 0.3771074380165289
   },
   {
    "range": "[0.6,0.9)",
    "n": 46,
    "success_rate": 0.717391304347826,
    "mean_conf": 0.6943478260869566
   },
   {
    "range": "[0.9,1.0)",
    "n": 5,
    "success_rate": 1.0,
    "mean_conf": 0.9380000000000001
   }
  ]
 },
 "subtask": {
  "n": 39,
  "success_rate": 0.717948717948718,
  "auroc_min_p_choice": 0.8766233766233766
 }
}
```

## heuristic  (9 closed-loop runs from `results/exp_heuristic`)

| condition | runs | success | collapsed | decisions | input tok/run | mean err (mm, clipped 250) | top-cup err (mm, clipped 250) | prim. fails | sim time (s) | lat med / p95 (s) | ejected cups |
|---|---|---|---|---|---|---|---|---|---|---|---|
| open_loop | 3 | 1/3 | 2 | 0 | 0 | 46.9 | 112.9 | 0 | 32.7 | – | 0 |
| coarse | 3 | 2/3 | 1 | 39.7 | 0 | 35.7 | 91.3 | 0 | 34.3 | 0.00 / 0.00 | 0 |
| matched | 3 | 1/3 | 2 | 61.7 | 0 | 59.1 | 162.4 | 0 | 33.7 | 0.00 / 0.00 | 0 |
| fixed | 3 | 1/3 | 2 | 48.3 | 0 | 80.9 | 168.8 | 0 | 29.1 | 0.00 / 0.00 | 0 |


### Calibration (449 decisions)

```json
{
 "n_decisions": 449,
 "p_choice": {
  "primitive_ok_rate": 1.0,
  "critical_n": 140,
  "critical_success_rate": 0.8285714285714286,
  "critical_auroc": 0.8038793103448276,
  "critical_brier": 0.15346356428571428,
  "bins": [
   {
    "range": "[0.0,0.6)",
    "n": 0,
    "success_rate": null,
    "mean_conf": null
   },
   {
    "range": "[0.6,0.9)",
    "n": 0,
    "success_rate": null,
    "mean_conf": null
   },
   {
    "range": "[0.9,1.0)",
    "n": 140,
    "success_rate": 0.8285714285714286,
    "mean_conf": 0.9409671428571428
   }
  ]
 },
 "api_confidence": {
  "primitive_ok_rate": 1.0,
  "critical_n": 140,
  "critical_success_rate": 0.8285714285714286,
  "critical_auroc": 0.8038793103448276,
  "critical_brier": 0.15345655650729492,
  "bins": [
   {
    "range": "[0.0,0.6)",
    "n": 0,
    "success_rate": null,
    "mean_conf": null
   },
   {
    "range": "[0.6,0.9)",
    "n": 0,
    "success_rate": null,
    "mean_conf": null
   },
   {
    "range": "[0.9,1.0)",
    "n": 140,
    "success_rate": 0.8285714285714286,
    "mean_conf": 0.9409637960971132
   }
  ]
 },
 "subtask": {
  "n": 23,
  "success_rate": 0.9130434782608695,
  "auroc_min_p_choice": 0.6666666666666666
 }
}
```
