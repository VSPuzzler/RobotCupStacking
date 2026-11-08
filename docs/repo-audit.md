# Repository audit and integration scope

Read against the supplied final proposal, November 8, 2026.

The repository implements the first milestone rather than merely a skeleton.
`scene.py` builds a discrete Drake plant with two iiwa7/WSG arms, inverse-dynamics
arm controllers, position-controlled fingers, a table, and three solid cylindrical
cups. The SDF files define compliant cups and a rigid table with hydroelastic
contact. `executor.py` initializes fixed cup positions and home joints, holds the
inactive arm, advances desired trajectories at 100 Hz, and exposes measured joints,
cup poses, finger widths, and simulation time.

`ik.py` constructs a shared kinematic model with welded fingers and no cups.
`solve` fixes the other arm, constrains the hand pose and minimum separation,
then retries with relaxed tolerances/home seeds. `cartesian_path` interpolates
poses and solves consecutive waypoints; `joint_trajectory` time-parameterizes them.
The clearance constraint covers the modeled robot/table geometry at waypoints,
not continuous collision certification or cup geometry.

`primitives.py` implements ten selectable primitive types plus a scripted
`pick_and_place` composite. `approach` and `transport` use rise/translate/descend;
`lower`, `lift`, and `retreat` reuse Cartesian deltas. `grasp` judges finger width,
`release` opens the hand, `park` returns home, and `reobserve` advances a short hold.
`PrimitiveResult` and the internal log already provide execution outcomes. Grasp
success is a width heuristic; it does not track attachment or guarantee retention.

`scripted_stack.py` supplies fixed starts, target slots, deterministic arm order,
a nine-step pick/place sequence per cup, JSON metrics, and optional Meshcat replay.
The committed result reports successful placement. Existing tests check reachable
poses, Cartesian IK, and a full scripted stack. The original final metric only
checks positions after a three-second hold; it does not measure stationarity.

Before this change there was no API dependency, client, option grounding,
observation schema, decision loop, or model-confidence logging. The proposal's
noise, confidence-scaled motions, randomized trials, disturbances, multimodal
input, predicate evaluation, and VLA comparison are future experiments, not
requirements to implement as part of this wiring task.

The integration adds an isolated HTTP adapter and fixed-start runner, preserving
all existing robot code. It uses the official Decisions schema: `input` messages,
a `questions` array containing `next_action` with `choices`, and a named entry in
an `answers` array with `probabilities` and independent `confidence`. Selected
probability is logged separately. Runtime guards constrain basic pick/place
ordering, while the model chooses among the grounded actions and reobservation.
No new cup-aware feasibility planner or confidence-dependent execution is added.

Reference: https://developers.openai.com/api/docs/guides/decisions

Live verification on November 8: a first funded attempt exposed redundant
approach/transport choices after their destination was reached. The option wrapper
now omits those completed motions; history includes arm/cup identity and task
instructions clarify the per-cup cycle. No scripted selection fallback was added.
The subsequent authenticated Decisions API trial completed all three cups in 30
decisions, including three reobservations. Final errors were 4.9/5.4/8.9 mm, with
all cups within 20 mm throughout the sampled three-second settling window.
The full decision log and local replay are in `results/decision_stack.json` and
`results/decision_stack.html`. This is one successful live trial, not a reliability
or confidence-calibration study.
