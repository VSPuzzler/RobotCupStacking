| task | condition | hints | model | success | calls / episode | commands / episode | refused commands (total) | sim time acting (s) | API latency / call (s) | API time / episode (s) | input tok / episode | output tok / episode | of which reasoning |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pyramid3 | agent_code | none | gpt-6-sol | 24/25 | 1 | 29 | 7 | 40.8 | 9.42 | 12.5 | 1806 | 1417 | 652 |
| pyramid3 | agent_direct | none | gpt-6-sol | 23/25 | 3 | 28 | 4 | 34.9 | 4.53 | 14.5 | 6765 | 1829 | 395 |

Failed episodes:
- pyramid3__agent_code__none__t3.json: max_replans: Program budget exhausted (4 programs)
- pyramid3__agent_direct__none__t20.json: agent_done: Agent declared done before the task was complete
- pyramid3__agent_direct__none__t21.json: agent_done: Agent declared done before the task was complete
