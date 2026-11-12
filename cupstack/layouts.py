"""Task layouts: where each cup must end up, who places it by default, and what must come first.

pyramid3: two base cups + one on top (the main study).
pyramid6: 3-2-1 pyramid (extension). Base cups 10 cm apart; each upper cup straddles two cups below.
"""
from dataclasses import dataclass, field

import numpy as np

from .scene import CUP_HEIGHT

PYR_X = 0.35
_Z1, _Z2, _Z3 = CUP_HEIGHT / 2, CUP_HEIGHT * 1.5, CUP_HEIGHT * 2.5


@dataclass
class Layout:
    name: str
    targets: dict              # cup -> (x, y, z_centre) final position
    plan: list                 # default [(arm, cup)] order = fixed assignment
    deps: dict                 # cup -> cups that must be placed first
    nominal_starts: dict       # cup -> (x, y) seed-0 start
    jitter: float = 0.0        # +- uniform jitter of starts for seed > 0 (m)
    ranges: dict = field(default_factory=dict)   # optional per-cup sampling box (seed > 0), else jitter

    def starts(self, seed: int) -> dict:
        if seed == 0:
            return dict(self.nominal_starts)
        from .scenarios import sample_starts
        if self.name == "pyramid3":
            return sample_starts(seed)
        from .scenarios import sample_jittered
        return sample_jittered(self, seed)


PYRAMID3 = Layout(
    "pyramid3",
    targets={"cup_left": (PYR_X, -0.05, _Z1), "cup_right": (PYR_X, 0.05, _Z1), "cup_top": (PYR_X, 0.0, _Z2)},
    plan=[("left", "cup_left"), ("right", "cup_right"), ("left", "cup_top")],
    deps={"cup_left": [], "cup_right": [], "cup_top": ["cup_left", "cup_right"]},
    nominal_starts={"cup_left": (0.35, -0.30), "cup_right": (0.35, 0.30), "cup_top": (0.50, -0.25)},
)

PYRAMID6 = Layout(
    "pyramid6",
    targets={"base_l": (PYR_X, -0.10, _Z1), "base_c": (PYR_X, 0.0, _Z1), "base_r": (PYR_X, 0.10, _Z1),
             "mid_l": (PYR_X, -0.05, _Z2), "mid_r": (PYR_X, 0.05, _Z2), "top": (PYR_X, 0.0, _Z3)},
    plan=[("left", "base_l"), ("right", "base_r"), ("left", "base_c"),
          ("left", "mid_l"), ("right", "mid_r"), ("left", "top")],
    deps={"base_l": [], "base_c": [], "base_r": [], "mid_l": ["base_l", "base_c"],
          "mid_r": ["base_c", "base_r"], "top": ["mid_l", "mid_r"]},
    nominal_starts={"base_l": (0.45, -0.40), "base_c": (0.58, -0.30), "base_r": (0.45, 0.40),
                    "mid_l": (0.43, -0.25), "mid_r": (0.43, 0.25), "top": (0.62, -0.45)},
    jitter=0.02,
)

LAYOUTS = {"pyramid3": PYRAMID3, "pyramid6": PYRAMID6}


def get_layout(name: str) -> Layout:
    return LAYOUTS[name]


def pairwise_min_distance(starts: dict) -> float:
    pts = [np.array(v) for v in starts.values()]
    return min(np.linalg.norm(a - b) for i, a in enumerate(pts) for b in pts[i + 1:])
