# Experiment summary

## gpt-6-luna  (12 closed-loop runs from `results/exp_gpt6luna`)

| condition | runs | success | collapsed | decisions | input tok/run | mean err (mm, clipped 250) | top-cup err (mm, clipped 250) | prim. fails | sim time (s) | lat med / p95 (s) | ejected cups |
|---|---|---|---|---|---|---|---|---|---|---|---|
| open_loop | 3 | 1/3 | 2 | 0 | 0 | 46.9 | 112.9 | 0 | 32.7 | – | 0 |
| coarse | 3 | 3/3 | 0 | 31.3 | 15083 | 5.9 | 4.9 | 0 | 41.5 | 0.29 / 0.60 | 0 |
| fixed | 3 | 1/3 | 2 | 52.7 | 25461 | 76.6 | 109.7 | 0 | 40.4 | 0.31 / 0.53 | 1 |
| conf | 3 | 2/3 | 1 | 45 | 21776 | 34.4 | 84.3 | 0 | 44.0 | 0.30 / 0.62 | 0 |
| conf_corr | 3 | 0/3 | 3 | 49.7 | 24296 | 117.4 | 197.1 | 0.3 | 51.2 | 0.29 / 0.61 | 1 |


### Calibration (536 decisions)

```json
{
 "n_decisions": 536,
 "p_choice": {
  "primitive_ok_rate": 0.9981343283582089,
  "critical_n": 145,
  "critical_success_rate": 0.7241379310344828,
  "critical_auroc": 0.6076190476190476,
  "critical_brier": 0.23674344827586205,
  "bins": [
   {
    "range": "[0.0,0.6)",
    "n": 83,
    "success_rate": 0.6867469879518072,
    "mean_conf": 0.4125301204819277
   },
   {
    "range": "[0.6,0.9)",
    "n": 57,
    "success_rate": 0.7543859649122807,
    "mean_conf": 0.6929824561403509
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
  "primitive_ok_rate": 0.9981343283582089,
  "critical_n": 145,
  "critical_success_rate": 0.7241379310344828,
  "critical_auroc": 0.6046428571428571,
  "critical_brier": 0.2614551724137931,
  "bins": [
   {
    "range": "[0.0,0.6)",
    "n": 98,
    "success_rate": 0.7040816326530612,
    "mean_conf": 0.3856122448979592
   },
   {
    "range": "[0.6,0.9)",
    "n": 42,
    "success_rate": 0.7380952380952381,
    "mean_conf": 0.6923809523809524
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
  "n": 33,
  "success_rate": 0.7272727272727273,
  "auroc_min_p_choice": 0.8912037037037037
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
