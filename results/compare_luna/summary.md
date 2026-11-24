| task | system | hints | model | success | calls / episode | commands / episode | failed commands (total) | sim time acting (s) | API latency / call (s) | API time / episode (s) | input tok / episode | output tok / episode | of which reasoning |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pyramid3 | agent_code | none | gpt-6-luna | 24/25 | 1 | 30 | 20 | 32.6 | 17.24 | 23.26 | 1818 | 2495 | 1939 |
| pyramid3 | agent_direct | none | gpt-6-luna | 24/25 | 6 | 31 | 86 | 39.3 | 5.72 | 33.65 | 15126 | 3769 | 1691 |
| pyramid3 | hierarchical | none | gpt-6-luna | 24/25 | 6 | 30 | 0 | 21.5 | 0.24 | 1.56 | 5513 | 0 | 0 |
| pyramid3 | scripted | - | - | 25/25 | 0 | 39 | 0 | 26.1 | - | 0 | 0 | 0 | 0 |

Failed episodes:
- pyramid3__agent_code__s18.json: max_replans: Program budget exhausted (4 programs)
- pyramid3__agent_direct__s25.json: max_turns: Call budget exhausted (30)
- pyramid3__hierarchical__s10.json: failed: Decisions API HTTP 503

Skill library creation, once, NOT included in the per-episode numbers above (gpt-6-luna, hints none): 1 call(s), 2085 input tokens, 2363 output tokens (of which 1658 reasoning), 23.1033 s. Skills: pick_cup, place_cup_in_slot.
