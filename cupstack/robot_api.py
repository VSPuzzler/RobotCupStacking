"""Raw robot interface for the agent-only baselines: pose goals, finger width, wait, state.

This is everything a high-level agent gets to act with. There are no primitives, skills,
preconditions or interlocks here: a pose goal goes straight to the collision-aware IK
(`ik.cartesian_path`) and the joint-trajectory controller (`DualArmSim.follow`).

    move_ee(arm, x, y, z, yaw=None, speed=0.3)   straight-line move of the grasp frame
    set_gripper(arm, width)                      finger separation in metres
    wait(seconds)                                hold still
    get_state()                                  measured cups / slots / arms (privileged)

Every command returns a JSON-safe dict with `ok` and `info`. A refused command (bad
arguments, outside the workspace box, no collision-free IK path) moves nothing and does
not raise. Only an exhausted episode budget raises (`BudgetExceeded`).
"""
from dataclasses import dataclass
import math

import numpy as np

from .ik import cartesian_path, joint_trajectory, top_down_pose
from .scene import ARM_NAMES, HOME_YAW, Q_HOME, WSG_CLOSED, WSG_OPEN
from .skills import World

WORKSPACE = {"x": (0.0, 0.85), "y": (-0.75, 0.75), "z": (0.0, 0.80)}   # grasp-frame box (m)
SPEED = (0.05, 1.0)          # fraction of the joint velocity limits
DEFAULT_SPEED = 0.3
MAX_WAIT = 2.0               # s per wait command
GRIPPER_SETTLE = 1.0         # s the simulation advances after a finger command
HOLD_XY = 0.02               # a cup counts as held if its axis is this close to the hand (m)
MAX_STATE_READS = 5000       # stops a program that polls the state forever


class BudgetExceeded(BaseException):
    """Episode budget used up. A BaseException so that agent-written `except Exception`
    blocks cannot swallow it."""


@dataclass
class Limits:
    max_commands: int = 200
    max_sim_time: float = 240.0


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class RobotAPI:
    def __init__(self, task, sim, prim, limits=None, obs_noise=0.0, obs_noise_z=0.0, noise_seed=0):
        self.task, self.sim, self.prim = task, sim, prim
        # Noise (off by default) is redrawn at each get_state, as in the skills policy.
        self.world = World(task, prim, obs_noise, obs_noise_z, noise_seed)
        self.limits = limits or Limits()
        self.command_log = []
        self.home = {a: prim.ik.fk(a, Q_HOME[a]).translation().round(4).tolist() for a in ARM_NAMES}
        self._t0 = None
        self._state_reads = 0

    # ---- bookkeeping -----------------------------------------------------------------
    def start_clock(self):
        """Budgets count from here (call after the initial settle)."""
        self._t0 = self.sim.time

    @property
    def sim_elapsed(self):
        return self.sim.time - (self.sim.time if self._t0 is None else self._t0)

    def _charge(self):
        if len(self.command_log) >= self.limits.max_commands:
            raise BudgetExceeded(f"command budget exhausted ({self.limits.max_commands})")
        if self.sim_elapsed >= self.limits.max_sim_time:
            raise BudgetExceeded(f"simulated-time budget exhausted ({self.limits.max_sim_time:g} s)")

    def _record(self, op, args, ok, info, t0, **measured):
        self.refresh_holding()
        args = {k: v if v is None or isinstance(v, (bool, str)) or _finite(v) else repr(v)[:40]
                for k, v in args.items()}          # keep the log JSON-safe whatever was passed
        row = {"i": len(self.command_log), "op": op, "args": args, "ok": bool(ok), "info": info,
               "sim_time_s": round(self.sim.time, 3), "sim_dt_s": round(self.sim.time - t0, 3),
               **measured}
        self.command_log.append(row)
        return dict(row)

    def refresh_holding(self):
        """Infer what each hand holds from geometry (there is no grasp primitive to tell us):
        fingers stalled at a cup's width, cup axis under the hand, fingertips within its height."""
        for arm in ARM_NAMES:
            width, ee, held = self.sim.finger_width(arm), self.world.ee(arm), None
            for cup, spec in self.task.cups.items():
                lo, hi = spec.grasp_width_range
                p = self.world.cup_xyz(cup)
                if (lo < width < hi and np.linalg.norm(p[:2] - ee[:2]) < HOLD_XY
                        and abs(ee[2] - p[2]) < spec.height / 2 + 0.01):
                    held = cup
                    break
            self.world.holding[arm] = held

    def _ee(self, arm):
        return self.world.ee(arm).round(4).tolist()

    # ---- the four calls --------------------------------------------------------------
    def move_ee(self, arm, x, y, z, yaw=None, speed=DEFAULT_SPEED):
        self._charge()
        t0 = self.sim.time
        speed = DEFAULT_SPEED if speed is None else speed
        args = {"arm": arm, "x": x, "y": y, "z": z, "yaw": yaw, "speed": speed}
        if arm not in ARM_NAMES:
            return self._record("move_ee", args, False, f"arm must be one of {list(ARM_NAMES)}", t0)
        for name, value in (("x", x), ("y", y), ("z", z), ("speed", speed)):
            if not _finite(value):
                return self._record("move_ee", args, False, f"{name} must be a finite number", t0,
                                    ee_xyz=self._ee(arm))
        if yaw is not None and not _finite(yaw):
            return self._record("move_ee", args, False, "yaw must be a finite number or null", t0,
                                ee_xyz=self._ee(arm))
        for name, value in (("x", x), ("y", y), ("z", z)):
            lo, hi = WORKSPACE[name]
            if not lo <= value <= hi:
                return self._record("move_ee", args, False,
                                    f"{name}={value:g} is outside the workspace [{lo}, {hi}]; nothing moved",
                                    t0, ee_xyz=self._ee(arm))
        if not SPEED[0] <= speed <= SPEED[1]:
            return self._record("move_ee", args, False,
                                f"speed must be in [{SPEED[0]}, {SPEED[1]}]; nothing moved", t0,
                                ee_xyz=self._ee(arm))
        other = ARM_NAMES[1 - ARM_NAMES.index(arm)]
        goal = top_down_pose([x, y, z], HOME_YAW[arm] if yaw is None else float(yaw))
        try:
            qs = cartesian_path(arm, goal, self.sim.q(arm), self.sim.q(other))
            if qs is None:
                return self._record(
                    "move_ee", args, False,
                    "refused: no collision-free IK solution along the straight line to that pose "
                    "(out of reach, or the other arm / the table is in the way); nothing moved",
                    t0, ee_xyz=self._ee(arm))
            self.sim.follow(arm, joint_trajectory(qs, v_scale=float(speed)))
        except RuntimeError as exc:      # Drake solver / simulator failure
            return self._record("move_ee", args, False, f"execution error: {str(exc)[:160]}", t0,
                                ee_xyz=self._ee(arm))
        return self._record("move_ee", args, True, "", t0, ee_xyz=self._ee(arm))

    def set_gripper(self, arm, width):
        self._charge()
        t0 = self.sim.time
        args = {"arm": arm, "width": width}
        if arm not in ARM_NAMES:
            return self._record("set_gripper", args, False, f"arm must be one of {list(ARM_NAMES)}", t0)
        if not _finite(width) or not WSG_CLOSED <= width <= WSG_OPEN:
            return self._record("set_gripper", args, False,
                                f"width must be a number in [{WSG_CLOSED}, {WSG_OPEN}] m; nothing moved", t0)
        try:
            self.sim.set_gripper(arm, float(width), duration=GRIPPER_SETTLE)
        except RuntimeError as exc:
            return self._record("set_gripper", args, False, f"execution error: {str(exc)[:160]}", t0)
        return self._record("set_gripper", args, True, "", t0,
                            finger_width_m=round(self.sim.finger_width(arm), 4))

    def wait(self, seconds):
        self._charge()
        t0 = self.sim.time
        args = {"seconds": seconds}
        if not _finite(seconds) or not 0 < seconds <= MAX_WAIT:
            return self._record("wait", args, False, f"seconds must be in (0, {MAX_WAIT}]", t0)
        self.sim.hold(float(seconds))
        return self._record("wait", args, True, "", t0)

    def refuse(self, op, args, info):
        """Log a command that could not even be dispatched (unknown op, malformed entry)."""
        self._charge()
        return self._record(str(op), args, False, info, self.sim.time)

    def get_state(self):
        """Same observation the hierarchical policy's selector receives (`World.observe`)."""
        self._state_reads += 1
        if self._state_reads > MAX_STATE_READS:
            raise BudgetExceeded(f"state-read budget exhausted ({MAX_STATE_READS})")
        self.refresh_holding()
        obs = self.world.observe([])
        obs.pop("history", None)
        return obs

    @property
    def done(self):
        self.refresh_holding()
        return self.world.done


class RobotHandle:
    """What an agent-written program sees as `robot`: the four calls and nothing else
    (no simulator, no plant, no world object to reach into)."""
    __slots__ = ("move_ee", "set_gripper", "wait", "get_state")

    def __init__(self, api: RobotAPI):
        object.__setattr__(self, "move_ee", api.move_ee)
        object.__setattr__(self, "set_gripper", api.set_gripper)
        object.__setattr__(self, "wait", api.wait)
        object.__setattr__(self, "get_state", api.get_state)

    def __setattr__(self, name, value):
        raise AttributeError("robot is read-only")
