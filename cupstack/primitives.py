"""Motion primitives: the executable action vocabulary the decision model will later choose from.

Every primitive plans with IK (straight-line Cartesian paths for anything near contact),
executes through DualArmSim, and returns a PrimitiveResult (ok flag + sim duration) so
callers (scripted today, model-driven later) can log outcomes.
"""
from dataclasses import dataclass

import numpy as np
from pydrake.all import RigidTransform

from .executor import DualArmSim
from .ik import cartesian_path, joint_trajectory, shared_ik, top_down_pose
from .scene import ARM_NAMES, CUP_HEIGHT, HOME_YAW, Q_HOME, WSG_CLOSED, WSG_OPEN

Z_SAFE = 0.32          # grasp-frame height for free-space transit (clears stacked cups)
Z_GRASP = 0.055        # grasp-frame height when pinching a cup on the table (cup centre + 1 cm)
GRASP_DZ = Z_GRASP - CUP_HEIGHT / 2   # grasp point relative to cup centre


@dataclass
class PrimitiveResult:
    name: str
    ok: bool
    sim_time: float
    info: str = ""


class Primitives:
    def __init__(self, sim: DualArmSim, z_safe=Z_SAFE, carry_v_scale=0.5):
        self.sim = sim
        self.z_safe = z_safe
        self.carry_v_scale = carry_v_scale    # slower carries keep a pinched cup from swinging
        self.ik = shared_ik()
        self.log: list[PrimitiveResult] = []

    # ---- helpers ---------------------------------------------------------------------
    def ee(self, arm) -> RigidTransform:
        return self.ik.fk(arm, self.sim.q(arm))

    def _linear(self, arm, X_goal, name, v_scale=0.5):
        t0 = self.sim.time
        other = ARM_NAMES[1 - ARM_NAMES.index(arm)]
        qs = cartesian_path(arm, X_goal, self.sim.q(arm), self.sim.q(other))
        if qs is None:
            res = PrimitiveResult(name, False, 0.0, "IK infeasible along path")
        else:
            self.sim.follow(arm, joint_trajectory(qs, v_scale=v_scale))
            res = PrimitiveResult(name, True, self.sim.time - t0)
        self.log.append(res)
        return res

    def _at(self, arm, xyz, yaw=None):
        return top_down_pose(xyz, HOME_YAW[arm] if yaw is None else yaw)

    # ---- primitive library -----------------------------------------------------------
    def approach(self, arm, xy, z=None, yaw=None, v_scale=0.5):
        """Move to a pre-grasp/pre-place pose above (x, y): rise to safe height if low,
        translate at constant height, then descend to z."""
        z_safe = self.z_safe
        z = z_safe if z is None else z
        p = self.ee(arm).translation()
        r = None
        if p[2] < z_safe - 1e-3 and z > p[2] + 1e-3 or np.linalg.norm(p[:2] - xy) > 0.03:
            r = self._linear(arm, self._at(arm, [p[0], p[1], max(p[2], z_safe)], yaw), "approach:rise", v_scale)
            if not r.ok: return r
            r = self._linear(arm, self._at(arm, [xy[0], xy[1], max(p[2], z_safe)], yaw), "approach:translate", v_scale)
            if not r.ok: return r
        return self._linear(arm, self._at(arm, [xy[0], xy[1], z], yaw), "approach:descend", v_scale)

    def move_delta(self, arm, dx=0.0, dy=0.0, dz=0.0, name=None):
        """Small Cartesian nudge (e.g. align_x_plus_5mm, lower_10mm, lift)."""
        X = self.ee(arm)
        X_goal = RigidTransform(X.rotation(), X.translation() + np.array([dx, dy, dz]))
        return self._linear(arm, X_goal, name or f"move_delta({dx:+.3f},{dy:+.3f},{dz:+.3f})", v_scale=0.3)

    def lower(self, arm, dz): return self.move_delta(arm, dz=-abs(dz), name=f"lower_{abs(dz)*1000:.0f}mm")
    def lift(self, arm, dz): return self.move_delta(arm, dz=abs(dz), name=f"lift_{abs(dz)*1000:.0f}mm")

    def grasp(self, arm, cup):
        """Close the gripper; ok iff fingers stall on the cup (not fully closed / not open)."""
        t0 = self.sim.time
        self.sim.set_gripper(arm, WSG_CLOSED, duration=1.0)
        w = self.sim.finger_width(arm)
        lo, hi = self.sim.cup_spec(cup).grasp_width_range   # (0.04, 0.09) for the 8 cm cup
        ok = lo < w < hi
        res = PrimitiveResult("grasp", ok, self.sim.time - t0, f"finger width {w*1000:.1f} mm")
        self.log.append(res)
        return res

    def release(self, arm):
        t0 = self.sim.time
        self.sim.set_gripper(arm, WSG_OPEN, duration=0.8)
        res = PrimitiveResult("release", True, self.sim.time - t0)
        self.log.append(res)
        return res

    def retreat(self, arm, dz=0.15):
        return self.lift(arm, dz)

    def park(self, arm):
        """Return the hand to its home pose (clear of the shared workspace)."""
        return self._linear(arm, self.ik.fk(arm, Q_HOME[arm]), "park")

    def transport(self, arm, xy, z):
        """Carry a grasped cup: rise to safe height, translate, descend to z."""
        return self.approach(arm, xy, z, v_scale=self.carry_v_scale)

    def reobserve(self):
        """Pause and re-read state (the decision model will receive an observation here)."""
        self.sim.hold(0.1)
        res = PrimitiveResult("reobserve", True, 0.1)
        self.log.append(res)
        return res

    # ---- composite scripted routine --------------------------------------------------
    def pick_and_place(self, arm, cup, target_xy, target_cup_z):
        """Scripted pick of `cup` and place with its centre at (target_xy, target_cup_z)."""
        cx, cy, _ = self.sim.cup_pose(cup).translation()
        spec = self.sim.cup_spec(cup)
        z_grasp = spec.height / 2 + spec.grasp_dz        # Z_GRASP for the standard cup
        steps = [
            lambda: self.approach(arm, (cx, cy), self.z_safe),
            lambda: self.lower(arm, self.z_safe - z_grasp),
            lambda: self.grasp(arm, cup),
            lambda: self.lift(arm, 0.12),
            lambda: self.transport(arm, target_xy, target_cup_z + spec.grasp_dz + 0.12),
            lambda: self.lower(arm, 0.12 - 0.004),
            lambda: self.release(arm),
            lambda: self.retreat(arm, 0.15),
            lambda: self.park(arm),
        ]
        for s in steps:
            r = s()
            if not r.ok:
                return r
        return PrimitiveResult("pick_and_place", True, 0.0)

    LIBRARY = ("approach", "move_delta", "lower", "lift", "grasp", "release",
               "retreat", "transport", "park", "reobserve")
