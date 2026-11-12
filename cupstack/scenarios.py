"""Randomized (but reachable and non-overlapping) cup start positions."""
import numpy as np

from .ik import shared_ik, top_down_pose
from .primitives import Z_GRASP, Z_SAFE
from .scene import ARM_NAMES, HOME_YAW, Q_HOME

# sampling boxes (x, y ranges) for each cup's start position
BOXES = {
    "cup_left": ((0.30, 0.50), (-0.36, -0.20)),
    "cup_right": ((0.30, 0.50), (0.20, 0.36)),
    "cup_top": ((0.42, 0.56), (-0.26, -0.14)),
}
ARM_OF = {"cup_left": "left", "cup_right": "right", "cup_top": "left"}
MIN_SEP = 0.13


def _reachable(cup, xy):
    ik, arm = shared_ik(), ARM_OF[cup]
    other = ARM_NAMES[1 - ARM_NAMES.index(arm)]
    return all(ik.solve(arm, top_down_pose([*xy, z], HOME_YAW[arm]), Q_HOME[arm], Q_HOME[other])
               is not None for z in (Z_SAFE, Z_GRASP))


def sample_starts(seed: int) -> dict:
    """{cup: (x, y)}; seed 0 returns the fixed nominal layout used in Updates 1-2."""
    if seed == 0:
        return {"cup_left": (0.35, -0.30), "cup_right": (0.35, 0.30), "cup_top": (0.50, -0.25)}
    rng = np.random.default_rng(seed)
    while True:
        s = {c: tuple(float(rng.uniform(*r)) for r in box) for c, box in BOXES.items()}
        pts = list(s.values())
        if all(np.linalg.norm(np.subtract(a, b)) > MIN_SEP
               for i, a in enumerate(pts) for b in pts[i + 1:]) and all(
                _reachable(c, xy) for c, xy in s.items()):
            return {c: tuple(round(v, 4) for v in xy) for c, xy in s.items()}


def sample_jittered(layout, seed: int, max_tries: int = 200) -> dict:
    """Nominal starts + uniform jitter (+-layout.jitter m), rejecting overlaps and unreachable cups."""
    rng = np.random.default_rng(seed)
    arm_of = {c: a for a, c in layout.plan}
    for _ in range(max_tries):
        s = {c: tuple(float(v + rng.uniform(-layout.jitter, layout.jitter)) for v in xy)
             for c, xy in layout.nominal_starts.items()}
        pts = list(s.values())
        if all(np.linalg.norm(np.subtract(a, b)) > MIN_SEP for i, a in enumerate(pts) for b in pts[i + 1:]):
            ik = shared_ik()
            ok = True
            for c, xy in s.items():
                arm = arm_of[c]
                other = ARM_NAMES[1 - ARM_NAMES.index(arm)]
                ok &= all(ik.solve(arm, top_down_pose([*xy, z], HOME_YAW[arm]), Q_HOME[arm], Q_HOME[other]) is not None
                          for z in (Z_SAFE, Z_GRASP))
            if ok:
                return {c: tuple(round(v, 4) for v in xy) for c, xy in s.items()}
    raise RuntimeError("could not sample a valid layout")
