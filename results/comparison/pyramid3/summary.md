## Per condition

| task | condition | variant | model | starts | obs noise (m) | success | 95% CI | calls | call p50 (s) | call p95 (s) | API / episode (s) | IQR | first call (s) | motion (s) | episode est. (s) | waiting | in tok | out tok | tok / success | $ / success |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pyramid3 | agent_direct | author | gpt-6-luna | random | 0.0 | 25/25 | [0.867, 1.0] | 3.0 | 5.223 | 8.879 | 15.52 | [14.22, 18.26] | 5.88 | 29.4 | 45.2 | 0.341 | 7459.0 | 2023.0 | 9649.0 | 0.00197 |
| pyramid3 | agent_direct | none | gpt-6-luna | random | 0.0 | 22/25 | [0.7, 0.958] | 7.0 | 6.034 | 10.879 | 39.03 | [31.83, 109.42] | 6.79 | 39.7 | 76.3 | 0.522 | 18018.0 | 4639.0 | 52364.0 | 0.01006 |
| pyramid3 | agent_direct | none | gpt-6-luna | random | 0.005 | 24/25 | [0.805, 0.993] | 8.0 | 4.765 | 7.874 | 34.71 | [22.88, 42.61] | 5.35 | 40.0 | 73.4 | 0.464 | 21055.0 | 4989.0 | 30243.0 | 0.00598 |
| pyramid3 | agent_direct | none | gpt-6-luna | random | 0.01 | 19/25 | [0.566, 0.885] | 7.0 | 4.893 | 8.774 | 38.47 | [24.32, 65.31] | 5.64 | 50.4 | 87.9 | 0.429 | 20355.0 | 5479.0 | 55021.0 | 0.01067 |
| pyramid3 | agent_direct | none | gpt-6-sol | random | 0.0 | 25/25 | [0.867, 1.0] | 3.0 | 4.288 | 5.792 | 13.62 | [13.14, 15.22] | 4.12 | 36.4 | 51.6 | 0.287 | 6783.0 | 1814.0 | 9328.0 | 0.03717 |
| pyramid3 | agent_code | author | gpt-6-luna | random | 0.0 | 25/25 | [0.867, 1.0] | 1.0 | 12.124 | 16.643 | 12.35 | [11.45, 15.18] | 12.29 | 30.0 | 42.0 | 0.303 | 2006.0 | 1816.0 | 4377.0 | 0.0013 |
| pyramid3 | agent_code | none | gpt-6-luna | random | 0.0 | 24/25 | [0.805, 0.993] | 1.0 | 12.903 | 19.44 | 14.99 | [12.43, 17.24] | 12.89 | 32.9 | 48.1 | 0.297 | 1818.0 | 1958.0 | 5833.0 | 0.00173 |
| pyramid3 | agent_code | none | gpt-6-luna | random | 0.005 | 24/25 | [0.805, 0.993] | 1.0 | 14.084 | 19.467 | 16.97 | [14.71, 23.57] | 14.94 | 33.0 | 51.8 | 0.327 | 1818.0 | 2172.0 | 6227.0 | 0.00186 |
| pyramid3 | agent_code | none | gpt-6-luna | random | 0.01 | 13/25 | [0.335, 0.7] | 4.0 | 13.557 | 22.293 | 45.77 | [21.0, 62.45] | 14.69 | 43.6 | 92.6 | 0.429 | 12861.0 | 6350.0 | 30167.0 | 0.00791 |
| pyramid3 | agent_code | none | gpt-6-sol | random | 0.0 | 25/25 | [0.867, 1.0] | 1.0 | 8.912 | 12.351 | 9.87 | [8.91, 13.63] | 9.26 | 43.7 | 54.9 | 0.196 | 1818.0 | 1235.0 | 4162.0 | 0.02088 |

Failed episodes:
- agent_code__none__gpt-6-luna__random__noise10mm__s11.json: Program budget exhausted (4 programs)
- agent_code__none__gpt-6-luna__random__noise10mm__s12.json: Program budget exhausted (4 programs)
- agent_code__none__gpt-6-luna__random__noise10mm__s13.json: Program budget exhausted (4 programs)
- agent_code__none__gpt-6-luna__random__noise10mm__s15.json: Program budget exhausted (4 programs)
- agent_code__none__gpt-6-luna__random__noise10mm__s18.json: Program budget exhausted (4 programs)
- agent_code__none__gpt-6-luna__random__noise10mm__s20.json: Program budget exhausted (4 programs)
- agent_code__none__gpt-6-luna__random__noise10mm__s23.json: Program budget exhausted (4 programs)
- agent_code__none__gpt-6-luna__random__noise10mm__s24.json: Stopped as complete, but the final check failed (a cup moved, toppled or is still held)
- agent_code__none__gpt-6-luna__random__noise10mm__s3.json: Program budget exhausted (4 programs)
- agent_code__none__gpt-6-luna__random__noise10mm__s4.json: Program budget exhausted (4 programs)
- agent_code__none__gpt-6-luna__random__noise10mm__s6.json: Program budget exhausted (4 programs)
- agent_code__none__gpt-6-luna__random__noise10mm__s9.json: Program budget exhausted (4 programs)
- agent_code__none__gpt-6-luna__random__noise5mm__s13.json: Program budget exhausted (4 programs)
- agent_code__none__gpt-6-luna__random__s12.json: Program budget exhausted (4 programs)
- agent_direct__none__gpt-6-luna__random__noise10mm__s12.json: Stopped as complete, but the final check failed (a cup moved, toppled or is still held)
- agent_direct__none__gpt-6-luna__random__noise10mm__s16.json: Agent declared done before the task was complete
- agent_direct__none__gpt-6-luna__random__noise10mm__s18.json: Agent declared done before the task was complete
- agent_direct__none__gpt-6-luna__random__noise10mm__s23.json: Agent declared done before the task was complete
- agent_direct__none__gpt-6-luna__random__noise10mm__s3.json: Agent declared done before the task was complete
- agent_direct__none__gpt-6-luna__random__noise10mm__s9.json: Agent declared done before the task was complete
- agent_direct__none__gpt-6-luna__random__noise5mm__s18.json: Agent declared done before the task was complete
- agent_direct__none__gpt-6-luna__random__s24.json: Call budget exhausted (30)
- agent_direct__none__gpt-6-luna__random__s3.json: Call budget exhausted (30)
- agent_direct__none__gpt-6-luna__random__s8.json: Call budget exhausted (30)
