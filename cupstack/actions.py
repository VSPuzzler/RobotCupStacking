"""Action space for the model-driven loop: observation, feasible options, execution.

The decision model never emits trajectories. Each decision it picks one option id; the option
maps to an existing primitive (or a short chain) that Drake plans with IK and executes. A
feasibility filter removes options whose preconditions fail or whose goal pose has no
collision-free IK solution, so every offered option is executable.

Perception: the model (and the primitive parameters) see a *reading* of the cup pose that may
carry synthetic noise (see perception.py); ground truth is used only for evaluation and for
the sub-task termination check. Motion options accept `max_step` (m): the hand moves at most
that far toward the option's goal, then the loop re-observes and re-decides.
"""
from dataclasses import dataclass

import numpy as np

from .decisions import Option
from .ik import top_down_pose
from .perception import PerceptionNoise
from .primitives import GRASP_DZ, Z_GRASP, Z_SAFE, Primitives, PrimitiveResult
from .scene import ARM_NAMES, HOME_YAW, Q_HOME, WSG_OPEN

PLACE_CLEARANCE = 0.004       # cup bottom stops this far above its support (m)
NUDGE = 0.005                 # fine-alignment step (m)
XY_NEAR = 0.02                # "above the object" tolerance (m)
LOWER_GATE = 0.04             # observed offset below which lowering toward a cup is offered (m)
CARRY_LIFT = 0.12             # height gained by lift_12cm (m)
MOTION_OPTIONS = ("approach_pick", "center_over_cup", "lower_to_grasp",
                  "transport_to_place", "lower_to_place")


@dataclass
class SubTask:
    arm: str
    cup: str
    target: tuple             # (x, y, z of cup centre when placed)


class ActionSpace:
    def __init__(self, prim: Primitives, noise: PerceptionNoise | None = None):
        self.prim, self.sim, self.noise = prim, prim.sim, noise
        self.history: list[dict] = []      # {id, ok} of recent actions for the observation
        self.sub: SubTask | None = None
        self._cup_obs = None

    def start(self, sub: SubTask):
        self.sub = sub
        self.history = []
        self.sense()

    # ---- sensing ---------------------------------------------------------------------
    def sense(self, n_avg: int = 1):
        """Take a fresh cup-pose reading (averaging n_avg independent readings)."""
        true = self.sim.cup_pose(self.sub.cup).translation()
        if self.noise is None:
            self._cup_obs = true
        else:
            self._cup_obs = self.noise.read(true, self.prim.ee(self.sub.arm).translation(), n_avg)

    def _facts(self, truth: bool = False):
        s, sim = self.sub, self.sim
        hand = self.prim.ee(s.arm).translation()
        cup = sim.cup_pose(s.cup).translation() if truth else self._cup_obs
        w = sim.finger_width(s.arm)
        tgt = np.array(s.target)
        hand_cup_xy = float(np.linalg.norm(hand[:2] - cup[:2]))
        closed_on_cup = 0.04 < w < 0.09
        held = bool(closed_on_cup and hand_cup_xy < XY_NEAR and abs(cup[2] - (hand[2] - GRASP_DZ)) < 0.03)
        offset = (cup[:2] - hand[:2]) if held else np.zeros(2)     # cup slip in the hand
        cup_tgt = tgt[:2] - cup[:2]
        placed = bool(np.linalg.norm(cup - tgt) < 0.02 and not held)
        state = "open" if w >= 0.09 else ("holding" if closed_on_cup else "closed_empty")
        return dict(hand=hand, cup=cup, w=w, tgt=tgt, hand_cup_xy=hand_cup_xy,
                    hand_tgt_xy=float(np.linalg.norm(hand[:2] - tgt[:2])), offset=offset,
                    cup_tgt=cup_tgt, held=held, placed=placed, gstate=state)

    @property
    def place_z(self):
        """Grasp-frame z at which the carried cup rests PLACE_CLEARANCE above its support."""
        return self.sub.target[2] + GRASP_DZ + PLACE_CLEARANCE

    def observe(self) -> dict:
        self.sense()                         # new decision -> new sensor reading
        f, s = self._facts(), self.sub
        r = lambda v, n=4: [round(float(x), n) for x in v]
        return {
            "arm": s.arm, "cup": s.cup, "sim_time_s": round(self.sim.time, 2),
            "gripper": {"width_mm": round(f["w"] * 1000, 1), "state": f["gstate"]},
            "hand_xyz": r(f["hand"]), "cup_xyz": r(f["cup"]), "target_cup_center": r(f["tgt"]),
            "hand_to_cup_xy_mm": round(f["hand_cup_xy"] * 1000, 1),
            "hand_to_target_xy_mm": round(f["hand_tgt_xy"] * 1000, 1),
            "cup_to_target_dxdy_mm": r(f["cup_tgt"] * 1000, 1),
            "cup_height_above_slot_mm": round((f["cup"][2] - f["tgt"][2]) * 1000, 1),
            "grasp_z": Z_GRASP, "safe_z": Z_SAFE,
            "cup_held": f["held"], "cup_placed": f["placed"],
            "recent_actions": self.history[-6:],
        }

    # ---- options ---------------------------------------------------------------------
    def _reachable(self, xyz) -> bool:
        s = self.sub
        other = ARM_NAMES[1 - ARM_NAMES.index(s.arm)]
        q = self.prim.ik.solve(s.arm, top_down_pose(xyz, HOME_YAW[s.arm]),
                               self.sim.q(s.arm), self.sim.q(other))
        return q is not None

    def options(self) -> list[Option]:
        f = self._facts()
        hand, cup, tgt = f["hand"], f["cup"], f["tgt"]
        open_, held = f["gstate"] == "open", f["held"]
        above_cup = f["hand_cup_xy"] < XY_NEAR
        above_tgt = held and float(np.linalg.norm(f["cup_tgt"])) < XY_NEAR   # cup (not hand) over slot
        lower_dz = (cup[2] - tgt[2]) - PLACE_CLEARANCE
        low = hand[2] <= Z_GRASP + 0.01
        opts = []

        def add(i, d, ok=True):
            if ok:
                opts.append(Option(i, d))

        add("approach_pick", "Move the open hand toward a pre-grasp pose above the cup at safe height.",
            open_ and not held and self._reachable([cup[0], cup[1], Z_SAFE]))
        add("center_over_cup", "Shift the open hand horizontally (same height) to be centered over the cup.",
            open_ and not held and hand[2] < Z_SAFE - 0.01 and f["hand_cup_xy"] > 0.002
            and self._reachable([cup[0], cup[1], hand[2]]))
        add("lower_to_grasp", "Lower the open hand straight down toward grasp height around the cup.",
            open_ and f["hand_cup_xy"] < LOWER_GATE and hand[2] > Z_GRASP + 0.005)
        add("close_gripper", "Close the gripper on the cup (hand must be at grasp height around it).",
            open_ and above_cup and low)
        add("lift_12cm", "Raise the hand (and any held cup) 12 cm.", f["gstate"] != "closed_empty")
        add("transport_to_place", "Carry the held cup toward the point above the target slot.",
            held and self._reachable([*(tgt[:2] - f["offset"]), self.place_z + CARRY_LIFT]))
        add("lower_to_place", "Lower the held cup onto its target slot until it nearly touches.",
            above_tgt and lower_dz > 0.003)
        add("release", "Open the gripper (releases a held cup, or reopens after a missed grasp).",
            f["gstate"] != "open")
        add("retreat_and_park", "Lift the open hand clear and return it to its home pose.", open_)
        for ax in ("x", "y"):
            for sign in (+1, -1):
                add(f"align_{ax}_{'plus' if sign > 0 else 'minus'}_5mm",
                    f"Shift the hand {'+' if sign > 0 else '-'}{ax} by 5 mm in the world frame.",
                    hand[2] < Z_SAFE + 0.01)
        add("lower_10mm", "Lower the hand by 10 mm.", hand[2] - 0.01 > Z_GRASP - 0.002)
        add("lift_10mm", "Raise the hand by 10 mm.", hand[2] + 0.01 < Z_SAFE + 0.05)
        add("reobserve", "Do nothing for 0.1 s and re-read the state.")
        return opts

    # ---- execution -------------------------------------------------------------------
    def _toward(self, goal, max_step, name):
        """Straight-line move toward `goal` (xyz), at most `max_step` metres."""
        p = self.prim
        cur = p.ee(self.sub.arm).translation()
        delta = np.asarray(goal, dtype=float) - cur
        dist = float(np.linalg.norm(delta))
        if max_step is not None and dist > max_step:
            delta = delta / dist * max_step
        return p._linear(self.sub.arm, p._at(self.sub.arm, cur + delta), name)

    def execute(self, option_id: str, max_step: float | None = None) -> PrimitiveResult:
        p, s = self.prim, self.sub
        f = self._facts()
        tgt, hand, cup = f["tgt"], f["hand"], f["cup"]
        if option_id == "approach_pick":
            if max_step is None or hand[2] < Z_SAFE - 0.03:
                r = p.approach(s.arm, (cup[0], cup[1]), Z_SAFE)
            else:
                r = self._toward([cup[0], cup[1], Z_SAFE], max_step, option_id)
        elif option_id == "center_over_cup":
            r = self._toward([cup[0], cup[1], hand[2]], max_step, option_id)
        elif option_id == "lower_to_grasp":
            r = p.lower(s.arm, max(0.002, min(hand[2] - Z_GRASP, max_step or 9.0)))
        elif option_id == "close_gripper":
            r = p.grasp(s.arm, s.cup)
        elif option_id == "lift_12cm":
            r = p.lift(s.arm, CARRY_LIFT)
        elif option_id == "transport_to_place":
            goal_xy = tgt[:2] - f["offset"]          # put the CUP (not the hand) over the slot
            z_pre = self.place_z + CARRY_LIFT
            if max_step is None:
                r = p.transport(s.arm, goal_xy, z_pre)
            elif hand[2] < Z_SAFE - 0.02 and np.linalg.norm(goal_xy - hand[:2]) > 0.01:
                r = self._toward([hand[0], hand[1], Z_SAFE], max_step, option_id)       # rise first
            elif np.linalg.norm(goal_xy - hand[:2]) > 0.005:
                r = self._toward([*goal_xy, hand[2]], max_step, option_id)              # then translate
            else:
                r = self._toward([*goal_xy, z_pre], max_step, option_id)                # then descend
        elif option_id == "lower_to_place":
            r = p.lower(s.arm, max(0.002, min((cup[2] - tgt[2]) - PLACE_CLEARANCE, max_step or 9.0)))
        elif option_id == "release":
            r = p.release(s.arm)
        elif option_id == "retreat_and_park":
            r = p.retreat(s.arm, 0.15)
            if r.ok:
                r = p.park(s.arm)
        elif option_id.startswith("align_"):
            _, ax, sign, _ = option_id.split("_")
            d = NUDGE * (1 if sign == "plus" else -1)
            r = p.move_delta(s.arm, dx=d if ax == "x" else 0.0, dy=d if ax == "y" else 0.0, name=option_id)
        elif option_id == "lower_10mm":
            r = p.lower(s.arm, 0.01)
        elif option_id == "lift_10mm":
            r = p.lift(s.arm, 0.01)
        elif option_id == "reobserve":
            r = p.reobserve()
        else:
            raise ValueError(f"unknown option {option_id}")
        self.history.append({"id": option_id, "ok": r.ok})
        return r

    def subtask_done(self) -> bool:
        """Ground truth: cup within tolerance of its slot, gripper open, hand back near home."""
        f = self._facts(truth=True)
        home = self.prim.ik.fk(self.sub.arm, Q_HOME[self.sub.arm]).translation()
        return bool(f["placed"] and f["gstate"] == "open"
                    and np.linalg.norm(f["hand"] - home) < 0.03 and f["w"] >= WSG_OPEN - 0.01)
