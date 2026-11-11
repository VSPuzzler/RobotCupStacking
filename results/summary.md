# Experiment summary

## gpt-6-luna  (8 closed-loop runs from `results/exp_gpt6luna`)

| condition | runs | success | collapsed | decisions | input tok/run | mean err (mm, clipped 250) | top-cup err (mm, clipped 250) | prim. fails | sim time (s) | lat med / p95 (s) | ejected cups |
|---|---|---|---|---|---|---|---|---|---|---|---|
| open_loop | 3 | 1/3 | 2 | 0 | 0 | 46.9 | 112.9 | 0 | 32.7 | – | 0 |
| coarse | 2 | 2/2 | 0 | 30.5 | 14688 | 7.6 | 6.2 | 0 | 39.8 | 0.30 / 0.60 | 0 |
| fixed | 2 | 1/2 | 1 | 54.5 | 26363 | 56.4 | 39.6 | 0 | 41.7 | 0.31 / 0.52 | 1 |
| conf | 2 | 1/2 | 1 | 47.5 | 22972 | 48.0 | 125.8 | 0 | 45.8 | 0.30 / 0.62 | 0 |
| conf_corr | 2 | 0/2 | 2 | 45.5 | 22193 | 128.6 | 242.1 | 0.5 | 45.5 | 0.30 / 0.61 | 1 |


### Calibration (356 decisions)

```json
{
 "n_decisions": 356,
 "p_choice": {
  "primitive_ok_rate": 0.9971910112359551,
  "critical_n": 98,
  "critical_success_rate": 0.7346938775510204,
  "critical_auroc": 0.6423611111111112,
  "critical_brier": 0.22609693877551018,
  "bins": [
   {
    "range": "[0.0,0.6)",
    "n": 57,
    "success_rate": 0.6842105263157895,
    "mean_conf": 0.4236842105263158
   },
   {
    "range": "[0.6,0.9)",
    "n": 37,
    "success_rate": 0.7837837837837838,
    "mean_conf": 0.687027027027027
   },
   {
    "range": "[0.9,1.0)",
    "n": 4,
    "success_rate": 1.0,
    "mean_conf": 0.9450000000000001
   }
  ]
 },
 "api_confidence": {
  "primitive_ok_rate": 0.9971910112359551,
  "critical_n": 98,
  "critical_success_rate": 0.7346938775510204,
  "critical_auroc": 0.6391559829059829,
  "critical_brier": 0.2499785714285714,
  "bins": [
   {
    "range": "[0.0,0.6)",
    "n": 68,
    "success_rate": 0.7205882352941176,
    "mean_conf": 0.3982352941176471
   },
   {
    "range": "[0.6,0.9)",
    "n": 26,
    "success_rate": 0.7307692307692307,
    "mean_conf": 0.6896153846153846
   },
   {
    "range": "[0.9,1.0)",
    "n": 4,
    "success_rate": 1.0,
    "mean_conf": 0.94
   }
  ]
 },
 "subtask": {
  "n": 22,
  "success_rate": 0.7727272727272727,
  "auroc_min_p_choice": 0.9058823529411765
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
