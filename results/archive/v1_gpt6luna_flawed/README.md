# v1 real-model batch (flawed design — archived, do not use for conclusions)

5 conditions x seeds 1-3 with gpt-6-luna (12 of 15 runs completed before the token ceiling; 308,721 input tokens).
All runs failed. Cause (design flaw, not a model result): at transit height the noisy cup reading jittered
(sigma ~ 9 mm/axis), the `lower_to_grasp` gate (observed offset < 20 mm) flickered off, and the model kept
choosing `approach_pick`, never lowering. Fixed afterwards by widening the gate to 40 mm, lowering the noise slope
(k 0.03 -> 0.02), a more explicit prompt, and a stuck-loop abort (12 identical options in a row).
