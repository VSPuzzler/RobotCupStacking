## Per condition

| task | condition | variant | model | starts | obs noise (m) | success | 95% CI | calls | call p50 (s) | call p95 (s) | API / episode (s) | IQR | first call (s) | motion (s) | episode est. (s) | waiting | in tok | out tok | tok / success | $ / success |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pyramid6 | skills | transfer | gpt-6-luna | random | 0.0 | 24/25 | [0.805, 0.993] | 6.0 | 0.27 | 0.732 | 2.02 | [1.71, 2.3] | 0.36 | 46.1 | 48.0 | 0.042 | 9150.0 | 0.0 | 9384.0 | 0.00106 |
| pyramid6 | agent_direct | none | gpt-6-luna | random | 0.0 | 22/25 | [0.7, 0.958] | 14.0 | 6.1 | 10.257 | 80.17 | [68.8, 102.7] | 6.98 | 79.1 | 161.5 | 0.502 | 52945.0 | 9404.0 | 83455.0 | 0.0152 |
| pyramid6 | agent_code | none | gpt-6-luna | random | 0.0 | 17/25 | [0.484, 0.828] | 2.0 | 18.43 | 28.005 | 31.54 | [21.79, 67.32] | 19.39 | 60.9 | 91.9 | 0.311 | 6609.0 | 4321.0 | 20462.0 | 0.00581 |

## Paired: skills vs baseline (same seeds)

Ratios are baseline / skills, per seed, then the median (bootstrap 95% CI). McNemar and sign tests are exact.

| task | starts | baseline | baseline model | seeds | both ok | skills only | baseline only | McNemar p | API time ratio | 95% CI | episode time ratio | 95% CI | skills faster | sign p | break-even (time) | break-even ($) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pyramid6 | random | agent_code/none | gpt-6-luna | 25 | 16 | 8 | 1 | 0.0391 | 18.77 | [10.778, 27.149] | 1.91 | [1.757, 2.357] | 25/25 | 5.96e-08 | 0.33 | 10.28 |
| pyramid6 | random | agent_direct/none | gpt-6-luna | 25 | 21 | 3 | 1 | 0.625 | 38.8 | [33.316, 56.652] | 3.35 | [3.147, 3.987] | 25/25 | 5.96e-08 | 0.13 | 1.52 |

One-time skill authoring (generated_pyramid3.json, gpt-6-sol): 1 call(s), 9.9 s, 2284 input / 992 output tokens.

Failed episodes:
- agent_code__none__gpt-6-luna__random__s0.json: Program budget exhausted (4 programs)
- agent_code__none__gpt-6-luna__random__s10.json: Program budget exhausted (4 programs)
- agent_code__none__gpt-6-luna__random__s17.json: Program budget exhausted (4 programs)
- agent_code__none__gpt-6-luna__random__s18.json: Program budget exhausted (4 programs)
- agent_code__none__gpt-6-luna__random__s19.json: Program budget exhausted (4 programs)
- agent_code__none__gpt-6-luna__random__s20.json: Program budget exhausted (4 programs)
- agent_code__none__gpt-6-luna__random__s6.json: Program budget exhausted (4 programs)
- agent_code__none__gpt-6-luna__random__s7.json: Program budget exhausted (4 programs)
- agent_direct__none__gpt-6-luna__random__s10.json: Call budget exhausted (30)
- agent_direct__none__gpt-6-luna__random__s18.json: Agent declared done before the task was complete
- agent_direct__none__gpt-6-luna__random__s19.json: Call budget exhausted (30)
- skills__transfer__gpt-6-luna__random__s14.json: Action failed: place_free_cup(left,cup_2,s1_0): step 3 (move_to) failed: approach:rise IK infeasible along path
