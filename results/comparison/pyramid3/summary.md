## Per condition

| task | condition | variant | model | starts | obs noise (m) | success | 95% CI | calls | call p50 (s) | call p95 (s) | API / episode (s) | IQR | first call (s) | motion (s) | episode est. (s) | waiting | in tok | out tok | tok / success | $ / success |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pyramid3 | skills | transfer | gpt-6-luna | random | 0.0 | 25/25 | [0.867, 1.0] | 3.0 | 0.216 | 0.712 | 0.9 | [0.68, 1.12] | 0.3 | 22.8 | 23.7 | 0.037 | 2851.0 | 0.0 | 2852.0 | 0.00029 |
| pyramid3 | skills | transfer | gpt-6-luna | random | 0.005 | 25/25 | [0.867, 1.0] | 3.0 | 0.258 | 0.51 | 0.86 | [0.71, 1.02] | 0.28 | 22.9 | 23.8 | 0.036 | 2851.0 | 0.0 | 2851.0 | 0.00029 |
| pyramid3 | skills | transfer | gpt-6-luna | random | 0.01 | 21/25 | [0.653, 0.936] | 3.0 | 0.194 | 0.491 | 0.9 | [0.63, 1.05] | 0.27 | 23.1 | 23.8 | 0.034 | 2852.0 | 0.0 | 3936.0 | 0.00039 |
| pyramid3 | agent_direct | author | gpt-6-luna | random | 0.0 | 25/25 | [0.867, 1.0] | 3.0 | 5.223 | 8.879 | 15.52 | [14.22, 18.26] | 5.88 | 29.4 | 45.2 | 0.341 | 7459.0 | 2023.0 | 9649.0 | 0.00197 |
| pyramid3 | agent_direct | none | gpt-6-luna | random | 0.0 | 22/25 | [0.7, 0.958] | 7.0 | 6.034 | 10.879 | 39.03 | [31.83, 109.42] | 6.79 | 39.7 | 76.3 | 0.522 | 18018.0 | 4639.0 | 52364.0 | 0.01006 |
| pyramid3 | agent_direct | none | gpt-6-sol | random | 0.0 | 25/25 | [0.867, 1.0] | 3.0 | 4.288 | 5.792 | 13.62 | [13.14, 15.22] | 4.12 | 36.4 | 51.6 | 0.287 | 6783.0 | 1814.0 | 9328.0 | 0.03717 |
| pyramid3 | agent_code | author | gpt-6-luna | random | 0.0 | 25/25 | [0.867, 1.0] | 1.0 | 12.124 | 16.643 | 12.35 | [11.45, 15.18] | 12.29 | 30.0 | 42.0 | 0.303 | 2006.0 | 1816.0 | 4377.0 | 0.0013 |
| pyramid3 | agent_code | none | gpt-6-luna | random | 0.0 | 24/25 | [0.805, 0.993] | 1.0 | 12.903 | 19.44 | 14.99 | [12.43, 17.24] | 12.89 | 32.9 | 48.1 | 0.297 | 1818.0 | 1958.0 | 5833.0 | 0.00173 |
| pyramid3 | agent_code | none | gpt-6-sol | random | 0.0 | 25/25 | [0.867, 1.0] | 1.0 | 8.912 | 12.351 | 9.87 | [8.91, 13.63] | 9.26 | 43.7 | 54.9 | 0.196 | 1818.0 | 1235.0 | 4162.0 | 0.02088 |

## Paired: skills vs baseline (same seeds)

Ratios are baseline / skills, per seed, then the median (bootstrap 95% CI). McNemar and sign tests are exact.

| task | starts | baseline | baseline model | seeds | both ok | skills only | baseline only | McNemar p | API time ratio | 95% CI | episode time ratio | 95% CI | skills faster | sign p | break-even (time) | break-even ($) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pyramid3 | random | agent_code/author | gpt-6-luna | 25 | 25 | 0 | 0 | 1.0 | 13.78 | [12.004, 19.483] | 1.78 | [1.743, 1.929] | 25/25 | 5.96e-08 | 0.86 | 17.97 |
| pyramid3 | random | agent_code/none | gpt-6-luna | 25 | 24 | 1 | 0 | 1.0 | 17.71 | [15.021, 24.112] | 2.03 | [1.942, 2.108] | 25/25 | 5.96e-08 | 0.7 | 16.99 |
| pyramid3 | random | agent_code/none | gpt-6-sol | 25 | 25 | 0 | 0 | 1.0 | 12.51 | [9.293, 15.201] | 2.31 | [2.178, 2.456] | 25/25 | 5.96e-08 | 1.1 | 0.94 |
| pyramid3 | random | agent_direct/author | gpt-6-luna | 25 | 25 | 0 | 0 | 1.0 | 17.7 | [15.054, 24.13] | 1.89 | [1.853, 1.989] | 25/25 | 5.96e-08 | 0.68 | 9.47 |
| pyramid3 | random | agent_direct/none | gpt-6-luna | 25 | 22 | 3 | 0 | 0.25 | 51.16 | [35.484, 113.959] | 3.25 | [2.984, 6.636] | 25/25 | 5.96e-08 | 0.26 | 3.63 |
| pyramid3 | random | agent_direct/none | gpt-6-sol | 25 | 25 | 0 | 0 | 1.0 | 15.66 | [13.725, 20.826] | 2.14 | [2.02, 2.196] | 25/25 | 5.96e-08 | 0.78 | 0.45 |

One-time skill authoring (generated_pyramid3.json, gpt-6-sol): 1 call(s), 9.9 s, 2284 input / 992 output tokens.

Failed episodes:
- agent_code__none__gpt-6-luna__random__s12.json: Program budget exhausted (4 programs)
- agent_direct__none__gpt-6-luna__random__s24.json: Call budget exhausted (30)
- agent_direct__none__gpt-6-luna__random__s3.json: Call budget exhausted (30)
- agent_direct__none__gpt-6-luna__random__s8.json: Call budget exhausted (30)
- skills__transfer__gpt-6-luna__random__noise10mm__s13.json: Action failed: place_free_cup(right,cup_right,s0_0): step 3 (move_to) failed: approach:translate IK infeasible along path
- skills__transfer__gpt-6-luna__random__noise10mm__s14.json: Invalid Decisions response: missing, duplicate, or refused next_action answer
- skills__transfer__gpt-6-luna__random__noise10mm__s4.json: Action failed: place_free_cup(right,cup_right,s0_1): step 0 (move_to) failed: approach:descend IK infeasible along path
- skills__transfer__gpt-6-luna__random__noise10mm__s5.json: No feasible action: only wait offered, task incomplete
