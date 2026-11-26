"""Two-level action vocabulary: general primitives + parameterised skills written in a small DSL.

* **General primitives** (`move_to`, `move_linear`, `move_delta`, `grasp`, `release`,
  `home`, `wait`) are task-agnostic and map 1:1 onto `Primitives`. Positions are given
  symbolically ("the grasp point of <cup>", "the top of <slot>"), and are resolved from
  measured state when the step executes.
* **Skills** are named, parameterised sequences of general primitives plus
  preconditions over a fixed predicate vocabulary. They can be hand-written
  (`HANDWRITTEN`) or authored by an LLM (`skill_agent.py`) from a scene description.
  Every spec goes through `validate_library` before any of it can run.
* **Grounding** binds skill parameters to scene entities and keeps only bindings whose
  preconditions hold *and* which pass the system guards (reachability, shared-workspace
  interlock). The surviving instances, together with a few always-available general
  primitives, are the options the decision policy chooses between.

Nothing here is specific to pyramids: entities are arms, cups and slots, and the task
supplies their geometry.
"""
from dataclasses import asdict, dataclass, field
import itertools
import re

import numpy as np

from .primitives import PrimitiveResult
from .scene import ARM_NAMES, Q_HOME
from .task import arm_reaches

TYPES = ("arm", "cup", "slot")
POINTS = ("centre", "top", "grasp")
MOVE_OPS = ("move_to", "move_linear", "move_delta", "home")
OPS = {   # op -> required step fields
    "move_to": ("arm", "target", "point", "dz"),
    "move_linear": ("arm", "target", "point", "dz"),
    "move_delta": ("arm", "dx", "dy", "dz"),
    "grasp": ("arm", "target"),
    "release": ("arm",),
    "home": ("arm",),
    "wait": ("seconds",),
}
OP_DOC = {
    "move_to": "Free-space transit: rise to the safe transit height, translate, then descend "
               "so the grasp frame sits at <point of target> + dz (vertical offset, m).",
    "move_linear": "Short straight-line Cartesian move of the grasp frame to <point of target> + dz. "
                   "Refused if the horizontal distance exceeds 5 cm; use it for vertical approach/insertion.",
    "move_delta": "Straight-line relative move of the grasp frame by (dx, dy, dz) m.",
    "grasp": "Close the fingers on the target cup; succeeds iff the finger width matches the cup.",
    "release": "Open the fingers.",
    "home": "Return the arm to its tucked home pose, clear of the shared workspace.",
    "wait": "Hold still for `seconds` (<= 1) and re-measure.",
}
POINT_DOC = {
    "centre": "geometric centre of the cup (measured) or of the cup that would occupy the slot",
    "top": "centre of the top face",
    "grasp": "where the grasp frame (midpoint between fingertips) must be to hold the cup; "
             "for a slot, the grasp-frame position at which a held cup sits exactly in the slot",
}
PREDICATES = {   # name -> argument types ("any" = cup or slot)
    "hand_empty": ("arm",),
    "holding": ("arm", "cup"),
    "at_home": ("arm",),
    "other_arm_home": ("arm",),
    "cup_free": ("cup",),          # on the table (not held, not in any slot)
    "cup_placed": ("cup",),        # resting in some slot
    "slot_empty": ("slot",),
    "slot_ready": ("slot",),       # every supporting slot is filled
    "fits": ("cup", "slot"),       # size class matches
    "reachable": ("arm", "any"),
}
PREDICATE_DOC = {
    "hand_empty": "the arm holds nothing", "holding": "the arm holds the cup",
    "at_home": "the arm is at its home pose", "other_arm_home": "the other arm is at its home pose",
    "cup_free": "the cup stands upright, not held and not in any slot",
    "cup_placed": "the cup rests in a slot", "slot_empty": "no cup is in the slot",
    "slot_ready": "every slot supporting this one is filled",
    "fits": "the cup's size class equals the slot's", "reachable": "the entity is in the arm's workspace",
}
LIMITS = {"dz": (-0.15, 0.40), "dx": (-0.05, 0.05), "dy": (-0.05, 0.05), "seconds": (0.0, 1.0)}
MAX_SKILLS, MAX_STEPS, MAX_PARAMS = 8, 14, 4
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
PRED_RE = re.compile(r"^\s*(not\s+)?([a-z_]+)\s*\(\s*([a-z0-9_,\s]*)\)\s*$")
GENERAL = ("wait", "home", "release", "raise")


class SkillError(ValueError):
    """A skill library or a skill instance that must not be executed."""


# ---------------------------------------------------------------------------------------
# Specification and validation
# ---------------------------------------------------------------------------------------
def parse_predicate(text):
    m = PRED_RE.match(text)
    if not m:
        raise SkillError(f"cannot parse precondition {text!r}; expected 'name(arg, ...)' or 'not name(...)'")
    args = [a.strip() for a in m.group(3).split(",") if a.strip()]
    return bool(m.group(1)), m.group(2), args


def _number(step, key, where):
    v = step.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
        raise SkillError(f"{where}: '{key}' must be a finite number")
    lo, hi = LIMITS[key]
    if not lo <= v <= hi:
        raise SkillError(f"{where}: '{key}'={v} outside [{lo}, {hi}]")
    return float(v)


def validate_skill(skill):
    """Return a normalised copy of one skill, or raise SkillError with a precise reason."""
    if not isinstance(skill, dict):
        raise SkillError("skill must be an object")
    name = skill.get("name")
    if not isinstance(name, str) or not NAME_RE.match(name) or name in GENERAL:
        raise SkillError(f"invalid skill name {name!r} (snake_case, <= 32 chars, not a general primitive)")
    params = skill.get("params")
    if not isinstance(params, list) or not 1 <= len(params) <= MAX_PARAMS:
        raise SkillError(f"{name}: params must be a list of 1..{MAX_PARAMS} entries")
    ptypes = {}
    for p in params:
        if not isinstance(p, dict) or p.get("type") not in TYPES or not isinstance(p.get("name"), str) \
                or not NAME_RE.match(p["name"]) or p["name"] in ptypes:
            raise SkillError(f"{name}: bad parameter {p!r}; types are {TYPES}")
        ptypes[p["name"]] = p["type"]

    def ref(value, allowed, where):
        if value not in ptypes or ptypes[value] not in allowed:
            raise SkillError(f"{where}: {value!r} must name a parameter of type {'/'.join(allowed)}")
        return value

    pre = []
    for text in skill.get("preconditions", []):
        if not isinstance(text, str):
            raise SkillError(f"{name}: preconditions must be strings")
        neg, pred, args = parse_predicate(text)
        if pred not in PREDICATES:
            raise SkillError(f"{name}: unknown predicate {pred!r}; known: {sorted(PREDICATES)}")
        sig = PREDICATES[pred]
        if len(args) != len(sig):
            raise SkillError(f"{name}: {pred} takes {len(sig)} argument(s)")
        for a, t in zip(args, sig):
            ref(a, ("cup", "slot") if t == "any" else (t,), f"{name}: {text}")
        pre.append(f"{'not ' if neg else ''}{pred}({', '.join(args)})")

    steps = skill.get("steps")
    if not isinstance(steps, list) or not 1 <= len(steps) <= MAX_STEPS:
        raise SkillError(f"{name}: steps must be a list of 1..{MAX_STEPS} entries")
    clean = []
    for i, step in enumerate(steps):
        where = f"{name} step {i}"
        if not isinstance(step, dict) or step.get("op") not in OPS:
            raise SkillError(f"{where}: op must be one of {sorted(OPS)}")
        op = step["op"]
        out = {"op": op}
        for key in OPS[op]:
            if key == "arm":
                out[key] = ref(step.get("arm"), ("arm",), where)
            elif key == "target":
                out[key] = ref(step.get("target"), ("cup",) if op == "grasp" else ("cup", "slot"), where)
            elif key == "point":
                if step.get("point") not in POINTS:
                    raise SkillError(f"{where}: point must be one of {POINTS}")
                out[key] = step["point"]
            else:
                out[key] = _number(step, key, where)
        clean.append(out)
    description = skill.get("description") or name
    if not isinstance(description, str):
        raise SkillError(f"{name}: description must be a string")
    return {"name": name, "description": description[:300], "params": params,
            "preconditions": pre, "steps": clean}


def validate_library(spec):
    """Validate a whole library: {'skills': [...]}. Returns a normalised copy."""
    if not isinstance(spec, dict) or not isinstance(spec.get("skills"), list):
        raise SkillError("library must be an object with a 'skills' list")
    if not 1 <= len(spec["skills"]) <= MAX_SKILLS:
        raise SkillError(f"library must contain 1..{MAX_SKILLS} skills")
    skills = [validate_skill(s) for s in spec["skills"]]
    names = [s["name"] for s in skills]
    if len(set(names)) != len(names):
        raise SkillError("skill names must be unique")
    out = {"skills": skills}
    for k in ("rationale", "source", "model"):
        if isinstance(spec.get(k), str):
            out[k] = spec[k]
    return out


def vocabulary():
    """Machine-readable description of the DSL, shared with the skill author."""
    return {
        "entity_types": list(TYPES),
        "ops": {op: {"fields": list(f), "doc": OP_DOC[op]} for op, f in OPS.items()},
        "points": POINT_DOC,
        "predicates": {p: {"args": list(a), "doc": PREDICATE_DOC[p]} for p, a in PREDICATES.items()},
        "numeric_limits": {k: list(v) for k, v in LIMITS.items()},
        "max_skills": MAX_SKILLS, "max_steps_per_skill": MAX_STEPS,
        "general_primitives_always_offered": {
            "wait": "hold 0.1 s and re-measure", "home(arm)": "park an arm",
            "release(arm)": "open a holding arm's fingers", "raise(arm)": "raise an arm's hand 5 cm"},
        "system_guards": [
            "a skill instance is offered only if all its preconditions hold",
            "every (arm, cup/slot) pair an arm moves to must be reachable by that arm",
            "an arm may only move in the shared workspace while the other arm is at home "
            "(the low-level policy can choose home(arm) at any time)",
        ],
    }


# Human-authored specific skills: the scripted pick_and_place split at the grasp.
HANDWRITTEN = validate_library({"source": "handwritten", "skills": [
    {"name": "pick", "description": "Pick a free cup from the table and lift it 12 cm.",
     "params": [{"name": "arm", "type": "arm"}, {"name": "cup", "type": "cup"}],
     "preconditions": ["hand_empty(arm)", "cup_free(cup)", "reachable(arm, cup)"],
     "steps": [
         {"op": "move_to", "arm": "arm", "target": "cup", "point": "grasp", "dz": 0.20},
         {"op": "move_linear", "arm": "arm", "target": "cup", "point": "grasp", "dz": 0.0},
         {"op": "grasp", "arm": "arm", "target": "cup"},
         {"op": "move_delta", "arm": "arm", "dx": 0.0, "dy": 0.0, "dz": 0.12}]},
    {"name": "place", "description": "Carry the held cup above a ready, empty, size-matching slot, "
                                     "lower it into the slot, release, retreat and park.",
     "params": [{"name": "arm", "type": "arm"}, {"name": "cup", "type": "cup"},
                {"name": "slot", "type": "slot"}],
     "preconditions": ["holding(arm, cup)", "slot_empty(slot)", "slot_ready(slot)",
                       "fits(cup, slot)", "reachable(arm, slot)"],
     "steps": [
         {"op": "move_to", "arm": "arm", "target": "slot", "point": "grasp", "dz": 0.12},
         {"op": "move_linear", "arm": "arm", "target": "slot", "point": "grasp", "dz": 0.004},
         {"op": "release", "arm": "arm"},
         {"op": "move_delta", "arm": "arm", "dx": 0.0, "dy": 0.0, "dz": 0.15},
         {"op": "home", "arm": "arm"}]},
]})


# ---------------------------------------------------------------------------------------
# World state, predicates and grounding
# ---------------------------------------------------------------------------------------
class World:
    """Symbolic view of measured simulator state, shared by grounding and execution."""

    def __init__(self, task, primitives, obs_noise=0.0, obs_noise_z=0.0, noise_seed=0):
        """obs_noise / obs_noise_z: std. dev. (m) of Gaussian noise on each cup's estimated
        x, y / z. Off (0) by default, which leaves every result bit-identical. A fresh
        estimate is drawn at each `observe` and then used for everything until the next one:
        what the model sees, the feasibility predicates, and the skills' motion targets.
        Task success is always judged on the true simulator poses."""
        self.task, self.prim, self.sim = task, primitives, primitives.sim
        self.holding = {a: None for a in ARM_NAMES}
        self._home = {a: primitives.ik.fk(a, Q_HOME[a]).translation() for a in ARM_NAMES}
        if obs_noise < 0 or obs_noise_z < 0:
            raise ValueError("observation noise must be non-negative")
        self.obs_noise, self.obs_noise_z = float(obs_noise), float(obs_noise_z)
        self._rng = np.random.default_rng(noise_seed) if (obs_noise or obs_noise_z) else None
        self._offset = {}

    def resample_noise(self):
        if self._rng is None:
            return
        offsets = {}
        for cup in self.task.cups:          # draw order (x, y[, z]) per cup keeps seeds reproducible
            x, y = self._rng.normal(0.0, self.obs_noise, 2)
            z = self._rng.normal(0.0, self.obs_noise_z) if self.obs_noise_z else 0.0
            offsets[cup] = np.array([x, y, z])
        self._offset = offsets

    # ---- geometry --------------------------------------------------------------------
    def cup_xyz(self, cup):
        """Estimated cup centre: the true pose plus the current observation noise, if any."""
        p = self.sim.cup_pose(cup).translation()
        return p + self._offset[cup] if cup in self._offset else p

    def ee(self, arm):
        return self.prim.ee(arm).translation()

    def slot_cup_spec(self, slot):
        size = self.task.slots[slot].size
        return next(c for c in self.task.cups.values() if c.size == size)

    def point(self, entity, point):
        if entity in self.task.cups:
            spec, centre = self.task.cups[entity], self.cup_xyz(entity)
        elif entity in self.task.slots:
            spec, centre = self.slot_cup_spec(entity), np.array(self.task.slots[entity].xyz, float)
        else:
            raise SkillError(f"unknown entity {entity!r}")
        offset = {"centre": 0.0, "top": spec.height / 2, "grasp": spec.grasp_dz}[point]
        return centre + np.array([0.0, 0.0, offset])

    def xy(self, entity):
        return self.point(entity, "centre")[:2]

    # ---- predicates ------------------------------------------------------------------
    def at_home(self, arm):
        return bool(np.linalg.norm(self.ee(arm) - self._home[arm]) < 0.01)

    def other(self, arm):
        return ARM_NAMES[1 - ARM_NAMES.index(arm)]

    def held(self, cup):
        return cup in self.holding.values()

    def slot_of(self, cup):
        if self.held(cup):
            return None
        if not self.upright(cup):         # a toppled cup near a slot does not fill it
            return None
        p = self.cup_xyz(cup)
        for name, slot in self.task.slots.items():
            if np.linalg.norm(p - np.array(slot.xyz)) < self.task.tol:
                return name
        return None

    def upright(self, cup, max_tilt_deg=15.0):
        R = self.sim.cup_pose(cup).rotation().matrix()
        return bool(R[2, 2] > np.cos(np.radians(max_tilt_deg)))

    def occupant(self, slot):
        return next((c for c in self.task.cups if self.slot_of(c) == slot), None)

    def predicate(self, name, args):
        a = args
        if name == "hand_empty": return self.holding[a[0]] is None
        if name == "holding": return self.holding[a[0]] == a[1]
        if name == "at_home": return self.at_home(a[0])
        if name == "other_arm_home": return self.at_home(self.other(a[0]))
        if name == "cup_free":
            return not self.held(a[0]) and self.slot_of(a[0]) is None and self.upright(a[0])
        if name == "cup_placed": return self.slot_of(a[0]) is not None
        if name == "slot_empty": return self.occupant(a[0]) is None
        if name == "slot_ready":
            return all(self.occupant(s) is not None for s in self.task.slots[a[0]].supports)
        if name == "fits": return self.task.cups[a[0]].size == self.task.slots[a[1]].size
        if name == "reachable": return arm_reaches(a[0], self.xy(a[1]))
        raise SkillError(f"unknown predicate {name}")

    @property
    def done(self):
        return all(self.occupant(s) is not None for s in self.task.slots) and \
            all(v is None for v in self.holding.values())

    def observe(self, history):
        self.resample_noise()
        cups = {}
        for c, spec in self.task.cups.items():
            holder = next((a for a, h in self.holding.items() if h == c), None)
            cups[c] = {"xyz": self.cup_xyz(c).round(4).tolist(), "size": spec.size,
                       "radius_m": spec.radius, "height_m": spec.height,
                       "held_by": holder, "in_slot": self.slot_of(c), "upright": self.upright(c)}
        slots = {s: {"xyz": list(v.xyz), "size": v.size, "supports": list(v.supports),
                     "occupant": self.occupant(s),
                     "ready": all(self.occupant(x) is not None for x in v.supports)}
                 for s, v in self.task.slots.items()}
        arms = {a: {"ee_xyz": self.ee(a).round(4).tolist(), "at_home": self.at_home(a),
                    "holding": self.holding[a],
                    "finger_width_m": round(self.sim.finger_width(a), 4)} for a in ARM_NAMES}
        return {"sim_time_s": round(self.sim.time, 3), "task": self.task.description,
                "cups": cups, "slots": slots, "arms": arms,
                "slots_remaining": sum(v["occupant"] is None for v in slots.values()),
                "history": history}


@dataclass
class Instance:
    """One grounded option: a skill with bound parameters, or a general primitive."""
    key: str
    kind: str                      # "skill" or "general"
    name: str
    binding: dict
    description: str
    steps: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def _moved_arms(steps, binding):
    """Arms a skill moves through the shared workspace (homing alone is always allowed)."""
    return {binding[s["arm"]] for s in steps if s["op"] in MOVE_OPS and s["op"] != "home"}


def _reach_pairs(steps, binding):
    return {(binding[s["arm"]], binding[s["target"]]) for s in steps
            if s["op"] in ("move_to", "move_linear") and "target" in s}


def ground(library, world):
    """All feasible options for the current state (the feasibility filter)."""
    task = world.task
    pools = {"arm": list(ARM_NAMES), "cup": list(task.cups), "slot": list(task.slots)}
    options = {}
    for skill in library["skills"]:
        names = [p["name"] for p in skill["params"]]
        types = [p["type"] for p in skill["params"]]
        for values in itertools.product(*(pools[t] for t in types)):
            binding = dict(zip(names, values))
            ok = True
            for text in skill["preconditions"]:
                neg, pred, args = parse_predicate(text)
                if world.predicate(pred, [binding[x] for x in args]) == neg:
                    ok = False
                    break
            if not ok:
                continue
            if any(not arm_reaches(a, world.xy(e)) for a, e in _reach_pairs(skill["steps"], binding)):
                continue
            if any(not world.at_home(world.other(a)) for a in _moved_arms(skill["steps"], binding)):
                continue
            key = f"{skill['name']}({','.join(values)})"
            desc = f"{skill['description']} [{', '.join(f'{k}={v}' for k, v in binding.items())}]"
            options[key] = Instance(key, "skill", skill["name"], binding, desc, skill["steps"])
    options["wait"] = Instance("wait", "general", "wait", {}, "Hold 0.1 s and re-measure the scene.")
    for arm in ARM_NAMES:
        if not world.at_home(arm):
            options[f"home({arm})"] = Instance(f"home({arm})", "general", "home", {"arm": arm},
                                               f"Return the {arm} arm to its home pose.")
            if world.at_home(world.other(arm)):
                options[f"raise({arm})"] = Instance(f"raise({arm})", "general", "raise", {"arm": arm},
                                                    f"Raise the {arm} hand 5 cm.")
        if world.holding[arm] is not None:
            options[f"release({arm})"] = Instance(f"release({arm})", "general", "release", {"arm": arm},
                                                  f"Open the {arm} fingers, dropping {world.holding[arm]} here.")
    return options


# ---------------------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------------------
def execute(instance, world):
    """Run an option step by step. Returns a PrimitiveResult summarising all sub-steps."""
    prim, sim = world.prim, world.sim
    t0, n0 = sim.time, len(prim.log)
    if instance.kind == "general":
        arm = instance.binding.get("arm")
        steps = {"wait": [{"op": "wait", "seconds": 0.1}],
                 "home": [{"op": "home", "arm": arm}],
                 "release": [{"op": "release", "arm": arm}],
                 "raise": [{"op": "move_delta", "arm": arm, "dx": 0.0, "dy": 0.0, "dz": 0.05}]}[instance.name]
        binding = {arm: arm} if arm else {}
    else:
        steps, binding = instance.steps, instance.binding
    for i, step in enumerate(steps):
        try:
            r = _step(step, binding, world)
        except SkillError as exc:
            r = PrimitiveResult(step["op"], False, 0.0, str(exc))
        if not r.ok:
            return PrimitiveResult(instance.key, False, sim.time - t0,
                                   f"step {i} ({step['op']}) failed: {r.name} {r.info}".strip())
    subs = [r.name for r in prim.log[n0:]]
    return PrimitiveResult(instance.key, True, sim.time - t0, " > ".join(subs))


def _step(step, binding, world):
    prim = world.prim
    op = step["op"]
    arm = binding.get(step.get("arm"))
    if op in MOVE_OPS and op != "home" and not world.at_home(world.other(arm)):
        raise SkillError(f"interlock: {world.other(arm)} arm must be home before {arm} moves")
    if op == "wait":
        return prim.reobserve() if step["seconds"] <= 0.1 else _hold(prim, step["seconds"])
    if op == "home":
        return prim.park(arm)
    if op == "release":
        world.holding[arm] = None
        return prim.release(arm)
    if op == "grasp":
        cup = binding[step["target"]]
        r = prim.grasp(arm, cup)
        world.holding[arm] = cup if r.ok else None
        return r
    if op == "move_delta":
        return prim.move_delta(arm, step["dx"], step["dy"], step["dz"])
    goal = world.point(binding[step["target"]], step["point"]) + np.array([0, 0, step["dz"]])
    if op == "move_to":
        if world.holding[arm] is not None:      # carrying: task's (slower) carry speed
            return prim.transport(arm, goal[:2], float(goal[2]))
        return prim.approach(arm, goal[:2], float(goal[2]))
    # move_linear
    here = world.ee(arm)
    if np.linalg.norm(goal[:2] - here[:2]) > 0.05:
        raise SkillError("move_linear horizontal distance > 5 cm; use move_to")
    d = goal - here
    return prim.move_delta(arm, float(d[0]), float(d[1]), float(d[2]),
                           name=f"move_linear({step['target']}.{step['point']}{step['dz']:+.3f})")


def _hold(prim, seconds):
    t0 = prim.sim.time
    prim.sim.hold(seconds)
    r = PrimitiveResult("wait", True, prim.sim.time - t0)
    prim.log.append(r)
    return r

