"""Seeded random cup start positions for `pyramid3`.

Ported from `claude/final-project` (`scenarios.sample_starts`) so that every system can be run
on the same layouts as the original 25-seed study (seeds 1, 3, 4, 5-26). Only the START
positions vary. There is no perception model here: every policy still reads exact poses from
the simulator.
"""
from dataclasses import replace

import numpy as np

from .ik import shared_ik, top_down_pose
from .scene import ARM_NAMES, HOME_YAW, Q_HOME

STUDY_SEEDS = (1, 3, 4, *range(5, 27))          # n = 25, as in the original study
BOXES = {                                       # per-cup sampling box: (x range, y range)
    "cup_left": ((0.30, 0.50), (-0.36, -0.20)),
    "cup_right": ((0.30, 0.50), (0.20, 0.36)),
    "cup_top": ((0.42, 0.56), (-0.26, -0.14)),
}
ARM_OF = {"cup_left": "left", "cup_right": "right", "cup_top": "left"}
MIN_SEP = 0.13                                  # minimum centre distance between any two cups (m)


def _reachable(task, cup, xy):
    ik, arm = shared_ik(), ARM_OF[cup]
    other = ARM_NAMES[1 - ARM_NAMES.index(arm)]
    spec = task.cups[cup]
    heights = (task.z_safe, spec.height / 2 + spec.grasp_dz)
    return all(ik.solve(arm, top_down_pose([*xy, z], HOME_YAW[arm]), Q_HOME[arm], Q_HOME[other])
               is not None for z in heights)


def sample_starts(task, seed):
    """{cup: (x, y)}. Seed 0 returns the task's own fixed starts."""
    if seed == 0:
        return dict(task.starts)
    if set(task.cups) != set(BOXES):
        raise ValueError(f"random starts are defined for pyramid3's cups only, not {task.name}")
    rng = np.random.default_rng(seed)
    while True:
        starts = {c: tuple(float(rng.uniform(*r)) for r in box) for c, box in BOXES.items()}
        points = list(starts.values())
        apart = all(np.linalg.norm(np.subtract(a, b)) > MIN_SEP
                    for i, a in enumerate(points) for b in points[i + 1:])
        if apart and all(_reachable(task, c, xy) for c, xy in starts.items()):
            return {c: tuple(round(v, 4) for v in xy) for c, xy in starts.items()}


def with_seed(task, seed):
    """The same task with seeded start positions (seed 0 = unchanged)."""
    if seed == 0:
        return task
    return replace(task, starts=sample_starts(task, seed), extra={**task.extra, "seed": seed})
