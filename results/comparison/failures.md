| task / condition | episodes | failed | cup left tilted on the stack (not seated) | cup knocked over off the pyramid | cup released off target (beyond tolerance, upright) | placed cup misread as out of its slot (observation noise) | next motion refused/infeasible (IK) and never recovered | ran out of budget with no physical fault |
|---|---|---|---|---|---|---|---|---|
| pyramid3 / agent_code | 25 | 1 | 0 | 0 | 0 | 0 | 1 | 0 |
| pyramid3 / agent_code (sol) | 25 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| pyramid3 / agent_code noise 10 mm | 25 | 12 | 0 | 5 | 3 | 1 | 1 | 2 |
| pyramid3 / agent_code noise 5 mm | 25 | 1 | 0 | 0 | 0 | 0 | 1 | 0 |
| pyramid3 / agent_code+author | 25 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| pyramid3 / agent_direct | 25 | 3 | 1 | 1 | 0 | 0 | 1 | 0 |
| pyramid3 / agent_direct (sol) | 25 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| pyramid3 / agent_direct noise 10 mm | 25 | 6 | 0 | 5 | 1 | 0 | 0 | 0 |
| pyramid3 / agent_direct noise 5 mm | 25 | 1 | 0 | 1 | 0 | 0 | 0 | 0 |
| pyramid3 / agent_direct+author | 25 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| pyramid3 / skills | 25 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| pyramid3 / skills noise 10 mm | 25 | 4 | 1 | 0 | 0 | 2 | 1 | 0 |
| pyramid3 / skills noise 5 mm | 25 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| pyramid6 / agent_code | 25 | 8 | 0 | 0 | 0 | 0 | 8 | 0 |
| pyramid6 / agent_direct | 25 | 3 | 0 | 2 | 0 | 0 | 1 | 0 |
| pyramid6 / skills | 25 | 1 | 0 | 0 | 0 | 0 | 1 | 0 |

| episode | mode | ended by | evidence |
|---|---|---|---|
| pyramid3 / agent_code, seed 12 | next motion refused/infeasible (IK) and never recovered | program budget (4) | 5 refused commands; holding cup_right when it stopped |
| pyramid3 / agent_code noise 10 mm, seed 3 | cup knocked over off the pyramid | program budget (4) | cup_right not upright at (-0.023, 0.204) |
| pyramid3 / agent_code noise 10 mm, seed 4 | placed cup misread as out of its slot (observation noise) | program budget (4) | cup_right truly 10 mm from s0_1, but the last observation showed the slot empty |
| pyramid3 / agent_code noise 10 mm, seed 6 | ran out of budget with no physical fault | program budget (4) | Program budget exhausted (4 programs) |
| pyramid3 / agent_code noise 10 mm, seed 9 | next motion refused/infeasible (IK) and never recovered | program budget (4) | 3 refused commands |
| pyramid3 / agent_code noise 10 mm, seed 11 | cup knocked over off the pyramid | program budget (4) | cup_left not upright at (0.193, -0.083) |
| pyramid3 / agent_code noise 10 mm, seed 12 | cup knocked over off the pyramid | program budget (4) | cup_top not upright at (0.351, 0.043) |
| pyramid3 / agent_code noise 10 mm, seed 13 | cup knocked over off the pyramid | program budget (4) | cup_right not upright at (0.274, 0.066) |
| pyramid3 / agent_code noise 10 mm, seed 15 | cup released off target (beyond tolerance, upright) | program budget (4) | cup_right ended 29 mm from s0_1 |
| pyramid3 / agent_code noise 10 mm, seed 18 | cup knocked over off the pyramid | program budget (4) | cup_top not upright at (3.883, -0.051) |
| pyramid3 / agent_code noise 10 mm, seed 20 | ran out of budget with no physical fault | program budget (4) | Program budget exhausted (4 programs) |
| pyramid3 / agent_code noise 10 mm, seed 23 | cup released off target (beyond tolerance, upright) | program budget (4) | cup_left ended 22 mm from s0_0 |
| pyramid3 / agent_code noise 10 mm, seed 24 | cup released off target (beyond tolerance, upright) | task_complete | cup_top ended 22 mm from s1_0 |
| pyramid3 / agent_code noise 5 mm, seed 13 | next motion refused/infeasible (IK) and never recovered | program budget (4) | 4 refused commands |
| pyramid3 / agent_direct, seed 3 | cup left tilted on the stack (not seated) | call budget (30) | cup_top not upright at s1_0 (z=0.128) |
| pyramid3 / agent_direct, seed 8 | cup knocked over off the pyramid | call budget (30) | cup_right not upright at (0.339, 0.336) |
| pyramid3 / agent_direct, seed 24 | next motion refused/infeasible (IK) and never recovered | call budget (30) | 22 refused commands; holding cup_right when it stopped |
| pyramid3 / agent_direct noise 10 mm, seed 3 | cup knocked over off the pyramid | agent declared done | cup_left not upright at (0.364, -0.068) |
| pyramid3 / agent_direct noise 10 mm, seed 9 | cup knocked over off the pyramid | agent declared done | cup_right not upright at (1.128, 0.263) |
| pyramid3 / agent_direct noise 10 mm, seed 12 | cup released off target (beyond tolerance, upright) | task_complete | cup_top ended 24 mm from s1_0 |
| pyramid3 / agent_direct noise 10 mm, seed 16 | cup knocked over off the pyramid | agent declared done | cup_right not upright at (0.007, 0.335) |
| pyramid3 / agent_direct noise 10 mm, seed 18 | cup knocked over off the pyramid | agent declared done | cup_top not upright at (1.777, 0.030) |
| pyramid3 / agent_direct noise 10 mm, seed 23 | cup knocked over off the pyramid | agent declared done | cup_right not upright at (11.612, 0.180) |
| pyramid3 / agent_direct noise 5 mm, seed 18 | cup knocked over off the pyramid | agent declared done | cup_right not upright at (-0.334, -0.175) |
| pyramid3 / skills noise 10 mm, seed 4 | next motion refused/infeasible (IK) and never recovered | skill step IK-infeasible | Action failed: place_free_cup(right,cup_right,s0_1): step 0 (move_to) failed: approach:des |
| pyramid3 / skills noise 10 mm, seed 5 | cup left tilted on the stack (not seated) | no feasible action | cup_top not upright at s1_0 (z=0.134) |
| pyramid3 / skills noise 10 mm, seed 13 | placed cup misread as out of its slot (observation noise) | skill step IK-infeasible | cup_left truly 5 mm from s0_0, but the last observation showed the slot empty |
| pyramid3 / skills noise 10 mm, seed 14 | placed cup misread as out of its slot (observation noise) | model refusal | cup_left truly 20 mm from s0_0, but the last observation showed the slot empty |
| pyramid6 / agent_code, seed 0 | next motion refused/infeasible (IK) and never recovered | program budget (4) | 4 refused commands; holding cup_3 when it stopped |
| pyramid6 / agent_code, seed 6 | next motion refused/infeasible (IK) and never recovered | program budget (4) | 6 refused commands; holding cup_3 when it stopped |
| pyramid6 / agent_code, seed 7 | next motion refused/infeasible (IK) and never recovered | program budget (4) | 7 refused commands; holding cup_5 when it stopped |
| pyramid6 / agent_code, seed 10 | next motion refused/infeasible (IK) and never recovered | program budget (4) | 6 refused commands; holding cup_3 when it stopped |
| pyramid6 / agent_code, seed 17 | next motion refused/infeasible (IK) and never recovered | program budget (4) | 4 refused commands; holding cup_4 when it stopped |
| pyramid6 / agent_code, seed 18 | next motion refused/infeasible (IK) and never recovered | program budget (4) | 4 refused commands; holding cup_2 when it stopped |
| pyramid6 / agent_code, seed 19 | next motion refused/infeasible (IK) and never recovered | program budget (4) | 10 refused commands; holding cup_2 when it stopped |
| pyramid6 / agent_code, seed 20 | next motion refused/infeasible (IK) and never recovered | program budget (4) | 5 refused commands; holding cup_2 when it stopped |
| pyramid6 / agent_direct, seed 10 | next motion refused/infeasible (IK) and never recovered | call budget (30) | 24 refused commands; holding cup_3 when it stopped |
| pyramid6 / agent_direct, seed 18 | cup knocked over off the pyramid | agent declared done | cup_4 not upright at (45.869, -0.086) |
| pyramid6 / agent_direct, seed 19 | cup knocked over off the pyramid | call budget (30) | cup_3 not upright at (0.407, 0.220) |
| pyramid6 / skills, seed 14 | next motion refused/infeasible (IK) and never recovered | skill step IK-infeasible | Action failed: place_free_cup(left,cup_2,s1_0): step 3 (move_to) failed: approach:rise IK  |
