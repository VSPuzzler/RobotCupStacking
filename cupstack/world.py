"""Measured scene state shared by every policy: cup / hand poses, slot occupancy, what each
hand holds, optional seeded observation noise, and the final settle check.

`World.observe` is the state JSON the agent baselines read (through `robot_api`). With observation noise on, a fresh estimate is drawn at every
observation; task success (`evaluate`) is always judged on the true simulator poses.
"""
import numpy as np

from .scene import ARM_NAMES, Q_HOME
from .task import arm_reaches


class StateError(ValueError):
    """A query about an entity the task does not have."""


class World:
    """Symbolic view of measured simulator state, shared by grounding and execution."""

    def __init__(self, task, primitives, obs_noise=0.0, obs_noise_z=0.0, noise_seed=0):
        """obs_noise / obs_noise_z: std. dev. (m) of Gaussian noise on each cup's estimated
        x, y / z. Off (0) by default, which leaves every result bit-identical. A fresh
        estimate is drawn at each `observe` and then used for everything until the next one:
        what the policy sees and the positions it plans motions to.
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
            raise StateError(f"unknown entity {entity!r}")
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
        raise StateError(f"unknown predicate {name}")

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


def evaluate(sim, world, task):
    """Every slot must hold a size-matching cup within tolerance for the settle window."""
    slots, success = {}, True
    for _ in range(30):
        sim.hold(task.settle / 30)
        for name, slot in task.slots.items():
            err, cup = min((float(np.linalg.norm(sim.cup_pose(c).translation() - np.array(slot.xyz))), c)
                           for c, spec in task.cups.items() if spec.size == slot.size)
            prev = slots.get(name, {}).get("max_settle_error_m", 0.0)
            slots[name] = {"cup": cup, "error_m": err, "max_settle_error_m": max(prev, err),
                           "pos": sim.cup_pose(cup).translation().tolist()}
            success &= err < task.tol and world.upright(cup)
    return {"success": bool(success), "slots": slots}
