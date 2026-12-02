## Per condition

| task | condition | variant | model | starts | obs noise (m) | success | 95% CI | calls | call p50 (s) | call p95 (s) | API / episode (s) | IQR | first call (s) | motion (s) | episode est. (s) | waiting | in tok | out tok | tok / success | $ / success |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pyramid6 | agent_direct | none | gpt-6-luna | random | 0.0 | 22/25 | [0.7, 0.958] | 14.0 | 6.1 | 10.257 | 80.17 | [68.8, 102.7] | 6.98 | 79.1 | 161.5 | 0.502 | 52945.0 | 9404.0 | 83455.0 | 0.0152 |
| pyramid6 | agent_code | none | gpt-6-luna | random | 0.0 | 17/25 | [0.484, 0.828] | 2.0 | 18.43 | 28.005 | 31.54 | [21.79, 67.32] | 19.39 | 60.9 | 91.9 | 0.311 | 6609.0 | 4321.0 | 20462.0 | 0.00581 |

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
