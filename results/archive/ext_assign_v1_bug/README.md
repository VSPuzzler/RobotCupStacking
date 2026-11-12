# Arm-assignment batch v1 — INVALID (bug, archived)

12 runs (seeds 5-16), 111,799 input tokens. 9 of 12 ended with a failed "assignment" after the first cup: when only one arm could
reach the next cup, the code sent a one-choice question and the Decisions API rejects questions with fewer than 2 choices
(`array_below_min_length`); the error was treated as a failed assignment. Fixed by not calling the API when there is a single
feasible candidate (forced choice). Results here must not be used.
