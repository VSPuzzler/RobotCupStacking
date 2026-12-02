"""Parametric stacking tasks: cup sizes, start poses, target slots and their supports.

A task is data, not code: the same simulator, primitives and decision policies run on
any `TaskSpec`. `pyramid3` reproduces the original fixed-start three-cup experiment
exactly (same cup names, sizes, starts, targets and arm plan).
"""
from dataclasses import dataclass, field, replace
import zlib

import numpy as np

PYR_X = 0.35             # pyramid centre line (world x)
GAP = 0.02               # clearance between neighbouring base cups (m)
Z_SAFE_MIN = 0.32        # default free-space transit height of the grasp frame
GRASP_Z_MIN = 0.05       # lowest grasp-frame height above a cup's bottom face (finger/table clearance)
TOL = 0.02               # placement tolerance (m)
SETTLE = 3.0             # cups must stay put this long after the final release (s)
START_JITTER = 0.05      # randomized starts: max displacement per axis from the nominal start (m)
START_CLEARANCE = 0.03   # randomized starts: min wall-to-wall gap to other cups and to slots (m)


@dataclass(frozen=True)
class CupSpec:
    radius: float = 0.04
    height: float = 0.09
    mass: float = 0.1
    size: str = "standard"            # compatibility class used to match cups to slots
    color: tuple = (0.85, 0.2, 0.2, 1.0)
    grasp_offset: float | None = None  # pinch height above the cup centre; None = legacy rule

    @property
    def grasp_dz(self):
        """Grasp-frame height relative to the cup centre. Default rule: 1 cm above centre,
        but never so low that the fingertips reach the surface the cup stands on."""
        if self.grasp_offset is not None:
            return self.grasp_offset
        return max(0.01, GRASP_Z_MIN - self.height / 2)

    @property
    def grasp_width_range(self):
        d = 2 * self.radius
        return 0.5 * d, d + 0.01

    def to_dict(self):
        return {"radius_m": self.radius, "height_m": self.height, "mass_kg": self.mass,
                "size": self.size, "grasp_offset_above_centre_m": self.grasp_dz}


STANDARD = CupSpec()
SMALL = CupSpec(radius=0.03, height=0.07, mass=0.06, size="small", color=(0.2, 0.45, 0.85, 1.0))


@dataclass(frozen=True)
class Slot:
    xyz: tuple                         # target cup-centre position
    size: str                          # cup size class that fits this slot
    supports: tuple = ()               # slots that must be filled first


@dataclass
class TaskSpec:
    name: str
    cups: dict                         # cup name -> CupSpec
    starts: dict                       # cup name -> (x, y) on the table
    slots: dict                        # slot name -> Slot
    assignment: dict                   # cup -> slot, used only by scripted / fixed-plan baselines
    plan: list                         # [(arm, cup)] reference order for the baselines
    description: str = ""
    tol: float = TOL
    settle: float = SETTLE
    carry_v_scale: float = 0.5         # fraction of joint velocity limits while carrying a cup
    # "tip": stock WSG point-contact tips (original experiment); "pad": patch-contact fingers,
    # which stop a pinched cup from pivoting about the finger axis (see scene._wsg_pad_sdf).
    gripper: str = "tip"
    extra: dict = field(default_factory=dict)

    def target(self, cup):
        return self.slots[self.assignment[cup]].xyz

    @property
    def targets(self):
        return {c: self.target(c) for c in self.assignment}

    @property
    def z_safe(self):
        """Transit height for the grasp frame: a carried cup must clear the tallest
        possible partial stack (everything but the highest slot) plus 5 cm."""
        top = sorted(s.xyz[2] + self._slot_height(n) / 2 for n, s in self.slots.items())
        stack_top = top[-2] if len(top) > 1 else 0.0
        tallest = max(c.height for c in self.cups.values())
        lowest_grasp = max(c.grasp_dz for c in self.cups.values())
        return max(Z_SAFE_MIN, stack_top + tallest / 2 + lowest_grasp + 0.05)

    def _slot_height(self, slot):
        return next(c.height for c in self.cups.values() if c.size == self.slots[slot].size)

    def to_dict(self):
        """Scene description handed to models (and logged)."""
        return {
            "name": self.name, "description": self.description,
            "cups": {c: {**s.to_dict(), "start_xy": list(self.starts[c])} for c, s in self.cups.items()},
            "slots": {n: {"xyz": list(s.xyz), "size": s.size, "supports": list(s.supports)}
                      for n, s in self.slots.items()},
            "placement_tolerance_m": self.tol, "safe_transit_z_m": self.z_safe,
            "gripper": self.gripper,
        }


def _pyramid_slots(row_sizes, gap=GAP):
    """row_sizes: list (base first) of CupSpec per row. Returns slots and their order."""
    rows = len(row_sizes)
    spacing = 2 * max(c.radius for c in row_sizes) + gap
    slots, z = {}, 0.0
    for r, cup in enumerate(row_sizes):
        n = rows - r
        zc = z + cup.height / 2
        for i in range(n):
            y = (i - (n - 1) / 2) * spacing
            supports = () if r == 0 else (f"s{r-1}_{i}", f"s{r-1}_{i+1}")
            slots[f"s{r}_{i}"] = Slot((PYR_X, round(float(y), 6), float(zc)), cup.size, supports)
        z += cup.height
    return slots


def pyramid3():
    """Original experiment: two base cups and one top cup, all standard size."""
    cups = {c: STANDARD for c in ("cup_left", "cup_right", "cup_top")}
    slots = _pyramid_slots([STANDARD, STANDARD])
    return TaskSpec(
        "pyramid3", cups,
        starts={"cup_left": (0.35, -0.30), "cup_right": (0.35, 0.30), "cup_top": (0.50, -0.25)},
        slots=slots,
        assignment={"cup_left": "s0_0", "cup_right": "s0_1", "cup_top": "s1_0"},
        plan=[("left", "cup_left"), ("right", "cup_right"), ("left", "cup_top")],
        description="Build a 3-cup pyramid: two base cups side by side, one cup on top.")


def pyramid3_small():
    """Same pyramid with smaller cups: every grasp/release height and spacing changes."""
    cups = {c: SMALL for c in ("cup_left", "cup_right", "cup_top")}
    return TaskSpec(
        "pyramid3_small", cups,
        starts={"cup_left": (0.35, -0.30), "cup_right": (0.35, 0.30), "cup_top": (0.50, -0.25)},
        slots=_pyramid_slots([SMALL, SMALL]),
        assignment={"cup_left": "s0_0", "cup_right": "s0_1", "cup_top": "s1_0"},
        plan=[("left", "cup_left"), ("right", "cup_right"), ("left", "cup_top")],
        description="Build a 3-cup pyramid of small cups: two base cups, one on top.",
        gripper="pad")


def pyramid3_mixed():
    """Standard base cups and a small top cup: the model must match cup size to slot."""
    cups = {"cup_a": STANDARD, "cup_b": SMALL, "cup_c": STANDARD}
    return TaskSpec(
        "pyramid3_mixed", cups,
        starts={"cup_a": (0.35, -0.30), "cup_b": (0.50, -0.25), "cup_c": (0.35, 0.30)},
        slots=_pyramid_slots([STANDARD, SMALL]),
        assignment={"cup_a": "s0_0", "cup_c": "s0_1", "cup_b": "s1_0"},
        plan=[("left", "cup_a"), ("right", "cup_c"), ("left", "cup_b")],
        description="Build a 3-cup pyramid: two standard cups as the base and the small cup on top.",
        gripper="pad")


def pyramid6():
    """Three-row pyramid (3 + 2 + 1 cups), three cups starting on each arm's side."""
    cups = {f"cup_{i}": STANDARD for i in range(6)}
    return TaskSpec(
        "pyramid6", cups,
        starts={"cup_0": (0.35, -0.30), "cup_1": (0.50, -0.25), "cup_2": (0.60, -0.14),
                "cup_3": (0.35, 0.30), "cup_4": (0.50, 0.25), "cup_5": (0.60, 0.14)},
        # A 4 cm gap: with 2 cm, placing the centre base cup nudges its neighbours.
        slots=_pyramid_slots([STANDARD] * 3, gap=0.04),
        assignment={"cup_0": "s0_0", "cup_3": "s0_2", "cup_1": "s0_1",
                    "cup_2": "s1_0", "cup_4": "s1_1", "cup_5": "s2_0"},
        plan=[("left", "cup_0"), ("right", "cup_3"), ("left", "cup_1"),
              ("left", "cup_2"), ("right", "cup_4"), ("right", "cup_5")],
        description="Build a 6-cup pyramid: three base cups, two in the middle row, one on top.",
        gripper="pad")


TASKS = {f.__name__: f for f in (pyramid3, pyramid3_small, pyramid3_mixed, pyramid6)}


def get_task(name, gripper=None):
    """gripper overrides the task's default ("pyramid3" keeps the original stock tips)."""
    if name not in TASKS:
        raise ValueError(f"Unknown task {name!r}; choose from {sorted(TASKS)}")
    task = TASKS[name]()
    return task if gripper is None else replace(task, gripper=gripper)


def randomize_starts(task, seed, jitter=START_JITTER, clearance=START_CLEARANCE, check=None,
                     max_draws=2000):
    """The same task with each cup's start moved uniformly by up to `jitter` in x and y.

    The draw depends only on (task name, seed, jitter), so every condition of a comparison
    sees exactly the same scene for a given seed (paired trials). A draw is rejected if two
    cups come closer than `clearance` wall to wall, a cup comes within `clearance` of any
    slot footprint, or a cup leaves the reach of the arm the reference plan uses for it.
    `check(task) -> bool` can add a stricter test (for example real IK); rejected draws are
    re-sampled from the same generator, so the result stays deterministic.
    """
    if jitter < 0 or clearance < 0:
        raise ValueError("jitter and clearance must be non-negative")
    rng = np.random.default_rng([int(seed), zlib.crc32(task.name.encode()), int(round(jitter * 1e4))])
    arm_of = {cup: arm for arm, cup in task.plan}
    slot_r = {n: max(c.radius for c in task.cups.values() if c.size == s.size)
              for n, s in task.slots.items()}
    for draw in range(max_draws):
        starts = {c: (round(float(x + rng.uniform(-jitter, jitter)), 4),
                      round(float(y + rng.uniform(-jitter, jitter)), 4))
                  for c, (x, y) in task.starts.items()}
        if not starts_valid(task, starts, arm_of, slot_r, clearance):
            continue
        out = replace(task, starts=starts, extra={**task.extra, "start_seed": int(seed),
                                                  "start_jitter_m": jitter, "start_draws": draw + 1})
        if check is None or check(out):
            return out
    raise ValueError(f"no valid start configuration for {task.name} seed {seed} in {max_draws} draws")


def starts_valid(task, starts, arm_of=None, slot_r=None, clearance=START_CLEARANCE):
    arm_of = arm_of or {cup: arm for arm, cup in task.plan}
    slot_r = slot_r or {n: max(c.radius for c in task.cups.values() if c.size == s.size)
                        for n, s in task.slots.items()}
    cups = list(starts)
    for i, a in enumerate(cups):
        ra = task.cups[a].radius
        if a in arm_of and not arm_reaches(arm_of[a], starts[a]):
            return False
        for b in cups[i + 1:]:
            if distance(starts[a], starts[b]) < ra + task.cups[b].radius + clearance:
                return False
        for name, slot in task.slots.items():
            if distance(starts[a], slot.xyz[:2]) < ra + slot_r[name] + clearance:
                return False
    return True


def cup_sdf(spec: CupSpec) -> str:
    """Solid compliant-hydroelastic cylinder with the given dimensions."""
    r, h, m = spec.radius, spec.height, spec.mass
    ixx = m * (3 * r * r + h * h) / 12
    izz = m * r * r / 2
    rgba = " ".join(f"{v:g}" for v in spec.color)
    geom = f"<geometry><cylinder><radius>{r}</radius><length>{h}</length></cylinder></geometry>"
    return f"""<?xml version="1.0"?>
<sdf version="1.7" xmlns:drake="http://drake.mit.edu">
  <model name="cup">
    <link name="cup">
      <inertial><mass>{m}</mass>
        <inertia><ixx>{ixx:.3g}</ixx><iyy>{ixx:.3g}</iyy><izz>{izz:.3g}</izz>
          <ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia>
      </inertial>
      <visual name="visual">{geom}<material><diffuse>{rgba}</diffuse></material></visual>
      <collision name="collision">{geom}
        <drake:proximity_properties>
          <drake:compliant_hydroelastic/>
          <drake:hydroelastic_modulus>5e6</drake:hydroelastic_modulus>
          <drake:mesh_resolution_hint>0.01</drake:mesh_resolution_hint>
          <drake:mu_dynamic>1.0</drake:mu_dynamic>
          <drake:mu_static>1.0</drake:mu_static>
          <drake:hunt_crossley_dissipation>1.0</drake:hunt_crossley_dissipation>
        </drake:proximity_properties>
      </collision>
    </link>
  </model>
</sdf>
"""


def arm_reaches(arm, xy):
    """Coarse reach heuristic: each arm works its own half of the table plus the centre strip."""
    sign = -1.0 if arm == "left" else 1.0
    return sign * float(xy[1]) >= -0.06 and 0.15 <= float(xy[0]) <= 0.62


def distance(a, b):
    return float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)))
