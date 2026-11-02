# Confidence-Aware Decision-Making for Dual-Arm Robotic Cup Stacking
6.4210 Robotic Manipulation final project — Vineet Saravanan, Akshar Cowlagi, Ishaan Vohra

## Status: Progress Update 1 (Nov 2) — dual-arm Drake sim, basic primitives, scripted cup placement

A Drake simulation of two KUKA iiwa7 arms with Schunk WSG-50 grippers builds a three-cup
pyramid (two base cups, one on top) with a scripted sequence of motion primitives.

```
pip install -r requirements.txt
python -m cupstack.scripted_stack --html results/scripted_stack.html --json results/scripted_stack.json
python -m pytest -q      # ~1 min; includes the full scripted run
```
`--html` writes a self-contained Meshcat replay (open in a browser; use it for the video).
Models (iiwa7, WSG) are fetched by Drake on first use, so the first run needs network access.

### Result (`results/scripted_stack.json`)
| cup | placement error |
|---|---|
| base-left (left arm) | 4.8 mm |
| base-right (right arm) | 5.5 mm |
| top (left arm) | 10.5 mm |

Success criterion from the proposal — every cup within 2 cm of its pyramid slot and
stationary 3 s after the last release — is met. ~30 s simulated time, ~1 min wall clock.

### Layout
| file | role |
|---|---|
| `cupstack/scene.py` | Plant/diagram: table, 2×(iiwa7 + WSG), cups, inverse-dynamics arm control, WSG position control, Meshcat |
| `cupstack/ik.py` | Collision-aware IK (self, arm–arm, arm–table via min-distance constraint), Cartesian paths, joint trajectories |
| `cupstack/executor.py` | `DualArmSim`: plays trajectories / gripper commands at 100 Hz, state queries (cup poses, finger width) |
| `cupstack/primitives.py` | Primitive library: `approach, move_delta, lower, lift, grasp, release, retreat, transport, park, reobserve`; each returns a `PrimitiveResult` (ok, sim time, info) |
| `cupstack/scripted_stack.py` | Scripted pyramid + success metrics |

### Modelling choices / known simplifications
- Cups are solid cylinders (r = 4 cm, h = 9 cm, 0.1 kg), compliant-hydroelastic, μ = 1. The top cup rests on the flat tops of two base cups spaced 10 cm apart (no nesting).
- Fingers pinch along world x for every grasp so the fingers never touch neighbouring cups.
- Cups are not in the IK collision model (only arms, hands, table); cup collisions are caught in simulation, not planning. The feasibility filter for the model-driven phase should add them.
- Observations are exact simulator poses (noise injection comes in a later milestone).
- The IK uses a retry ladder (looser tolerance, then re-seed from home) because SNOPT occasionally fails on a feasible waypoint.

### Next (Progress Update 2, Nov 13)
Wrap `Primitives` as the option set for the Decisions API (`next_action`), log `p_choice` and API confidence per decision, run closed-loop from fixed starts.
