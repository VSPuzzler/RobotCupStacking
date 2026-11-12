# Experiment summary

## gpt-6-luna  (125 closed-loop runs from `results/exp_gpt6luna`)

| condition | runs | success | collapsed | decisions | input tok/run | mean err (mm, clipped 250) | top-cup err (mm, clipped 250) | prim. fails | sim time (s) | lat med / p95 (s) | ejected cups |
|---|---|---|---|---|---|---|---|---|---|---|---|
| open_loop | 25 | 2/25 | 19 | 0 | 0 | 122.5 | 171.0 | 0 | 25.7 | – | 8 |
| coarse | 25 | 14/25 | 11 | 36.6 | 17723 | 64.2 | 105.9 | 0.9 | 38.6 | 0.30 / 0.69 | 4 |
| matched | 25 | 8/25 | 14 | 51.8 | 25180 | 99.3 | 140.4 | 0.3 | 32.8 | 0.30 / 0.62 | 0 |
| fixed | 25 | 9/25 | 13 | 49.1 | 23692 | 79.9 | 124.4 | 0.4 | 37.2 | 0.30 / 0.75 | 3 |
| conf | 25 | 11/25 | 14 | 43.5 | 21209 | 79.3 | 129.4 | 0.6 | 39.8 | 0.30 / 0.66 | 5 |
| conf_corr | 25 | 14/25 | 11 | 38.5 | 18665 | 62.5 | 99.8 | 0.3 | 38.7 | 0.30 / 0.66 | 6 |


### Success with 95% Wilson intervals

| condition | success | 95% Wilson CI |
|---|---|---|
| open_loop | 2/25 = 8% | [2%, 25%] |
| coarse | 14/25 = 56% | [37%, 73%] |
| matched | 8/25 = 32% | [17%, 52%] |
| fixed | 9/25 = 36% | [20%, 55%] |
| conf | 11/25 = 44% | [27%, 63%] |
| conf_corr | 14/25 = 56% | [37%, 73%] |


### Sensitivity: excluding runs with an ejected cup (simulator artifact)

| condition | all runs | runs with an ejected cup | success excluding ejected runs |
|---|---|---|---|
| coarse | 14/25 | 4 | 14/21 = 67% |
| matched | 8/25 | 0 | 8/25 = 32% |
| fixed | 9/25 | 3 | 9/22 = 41% |
| conf | 11/25 | 5 | 11/20 = 55% |
| conf_corr | 14/25 | 6 | 14/19 = 74% |


### Paired comparisons (same seed = same layout and noise draw)

| A vs B | seeds | A only | B only | exact McNemar p | decisions A / B (mean) |
|---|---|---|---|---|---|
| open_loop vs coarse | 25 | 0 | 12 | 0.000 | 0.0 / 36.6 |
| open_loop vs matched | 25 | 1 | 7 | 0.070 | 0.0 / 51.8 |
| open_loop vs fixed | 25 | 1 | 8 | 0.039 | 0.0 / 49.1 |
| open_loop vs conf | 25 | 1 | 10 | 0.012 | 0.0 / 43.5 |
| open_loop vs conf_corr | 25 | 1 | 13 | 0.002 | 0.0 / 38.5 |
| coarse vs matched | 25 | 9 | 3 | 0.146 | 36.6 / 51.8 |
| coarse vs fixed | 25 | 10 | 5 | 0.302 | 36.6 / 49.1 |
| coarse vs conf | 25 | 8 | 5 | 0.581 | 36.6 / 43.5 |
| coarse vs conf_corr | 25 | 7 | 7 | 1.000 | 36.6 / 38.5 |
| matched vs fixed | 25 | 3 | 4 | 1.000 | 51.8 / 49.1 |
| matched vs conf | 25 | 5 | 8 | 0.581 | 51.8 / 43.5 |
| matched vs conf_corr | 25 | 4 | 10 | 0.180 | 51.8 / 38.5 |
| fixed vs conf | 25 | 5 | 7 | 0.774 | 49.1 / 43.5 |
| fixed vs conf_corr | 25 | 4 | 9 | 0.267 | 49.1 / 38.5 |
| conf vs conf_corr | 25 | 5 | 8 | 0.581 | 43.5 / 38.5 |


### Calibration (5480 decisions)

```json
{
 "n_decisions": 5480,
 "p_choice": {
  "primitive_ok_rate": 0.9883211678832117,
  "critical_n": 1270,
  "critical_success_rate": 0.6984251968503937,
  "critical_auroc": 0.6439269282734951,
  "critical_brier": 0.23126086614173225,
  "bins": [
   {
    "range": "[0.0,0.6)",
    "n": 802,
    "success_rate": 0.6384039900249376,
    "mean_conf": 0.4210972568578554
   },
   {
    "range": "[0.6,0.9)",
    "n": 427,
    "success_rate": 0.7868852459016393,
    "mean_conf": 0.7141451990632318
   },
   {
    "range": "[0.9,1.0)",
    "n": 41,
    "success_rate": 0.9512195121951219,
    "mean_conf": 0.9363414634146342
   }
  ],
  "critical_auroc_ci95": [
   0.6009103123300326,
   0.6877994729875473
  ]
 },
 "api_confidence": {
  "primitive_ok_rate": 0.9883211678832117,
  "critical_n": 1270,
  "critical_success_rate": 0.6984251968503937,
  "critical_auroc": 0.6393393402233009,
  "critical_brier": 0.2538247244094488,
  "bins": [
   {
    "range": "[0.0,0.6)",
    "n": 885,
    "success_rate": 0.6463276836158192,
    "mean_conf": 0.38096045197740114
   },
   {
    "range": "[0.6,0.9)",
    "n": 348,
    "success_rate": 0.8045977011494253,
    "mean_conf": 0.7135057471264368
   },
   {
    "range": "[0.9,1.0)",
    "n": 37,
    "success_rate": 0.9459459459459459,
    "mean_conf": 0.9337837837837838
   }
  ],
  "critical_auroc_ci95": [
   0.5969823343139466,
   0.68376930374418
  ]
 },
 "subtask": {
  "n": 315,
  "success_rate": 0.7714285714285715,
  "auroc_min_p_choice": 0.742912665752172
 }
}
```

## rule-based  (75 closed-loop runs from `results/exp_heuristic`)

| condition | runs | success | collapsed | decisions | input tok/run | mean err (mm, clipped 250) | top-cup err (mm, clipped 250) | prim. fails | sim time (s) | lat med / p95 (s) | ejected cups |
|---|---|---|---|---|---|---|---|---|---|---|---|
| open_loop | 25 | 2/25 | 19 | 0 | 0 | 122.5 | 171.0 | 0 | 25.7 | – | 8 |
| coarse | 25 | 9/25 | 16 | 36.0 | 0 | 90.8 | 145.4 | 0.2 | 29.6 | 0.00 / 0.00 | 0 |
| matched | 25 | 8/25 | 13 | 62.1 | 0 | 72.0 | 128.3 | 0 | 32.9 | 0.00 / 0.00 | 1 |
| fixed | 25 | 15/25 | 9 | 49 | 0 | 56.6 | 91.2 | 0 | 32.0 | 0.00 / 0.00 | 0 |


### Success with 95% Wilson intervals

| condition | success | 95% Wilson CI |
|---|---|---|
| open_loop | 2/25 = 8% | [2%, 25%] |
| coarse | 9/25 = 36% | [20%, 55%] |
| matched | 8/25 = 32% | [17%, 52%] |
| fixed | 15/25 = 60% | [41%, 77%] |


### Sensitivity: excluding runs with an ejected cup (simulator artifact)

| condition | all runs | runs with an ejected cup | success excluding ejected runs |
|---|---|---|---|
| coarse | 9/25 | 0 | 9/25 = 36% |
| matched | 8/25 | 1 | 8/24 = 33% |
| fixed | 15/25 | 0 | 15/25 = 60% |


### Paired comparisons (same seed = same layout and noise draw)

| A vs B | seeds | A only | B only | exact McNemar p | decisions A / B (mean) |
|---|---|---|---|---|---|
| open_loop vs coarse | 25 | 2 | 9 | 0.065 | 0.0 / 36.0 |
| open_loop vs matched | 25 | 1 | 7 | 0.070 | 0.0 / 62.1 |
| open_loop vs fixed | 25 | 1 | 14 | 0.001 | 0.0 / 49.0 |
| coarse vs matched | 25 | 6 | 5 | 1.000 | 36.0 / 62.1 |
| coarse vs fixed | 25 | 3 | 9 | 0.146 | 36.0 / 49.0 |
| matched vs fixed | 25 | 2 | 9 | 0.065 | 62.1 / 49.0 |


### Calibration (3679 decisions)

```json
{
 "n_decisions": 3679,
 "p_choice": {
  "primitive_ok_rate": 0.9983691220440337,
  "critical_n": 967,
  "critical_success_rate": 0.7993795243019648,
  "critical_auroc": 0.768084581427295,
  "critical_brier": 0.17904528105480866,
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
    "n": 967,
    "success_rate": 0.7993795243019648,
    "mean_conf": 0.9405778697001034
   }
  ],
  "critical_auroc_ci95": [
   0.7407685330128893,
   0.7948547872714233
  ]
 },
 "api_confidence": {
  "primitive_ok_rate": 0.9983691220440337,
  "critical_n": 967,
  "critical_success_rate": 0.7993795243019648,
  "critical_auroc": 0.768084581427295,
  "critical_brier": 0.17903770738307193,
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
    "n": 967,
    "success_rate": 0.7993795243019648,
    "mean_conf": 0.9405697057010405
   }
  ],
  "critical_auroc_ci95": [
   0.7407685330128893,
   0.7948547872714233
  ]
 },
 "subtask": {
  "n": 177,
  "success_rate": 0.8361581920903954,
  "auroc_min_p_choice": 0.5645386766076421
 }
}
```
