"""Run the Drake simulation: joint trajectories for each arm, gripper commands, state queries."""
import numpy as np
from pydrake.all import RigidTransform, Simulator

from .scene import ARM_NAMES, Q_HOME, WSG_OPEN, build_scene

CMD_DT = 0.01        # command update period (s): zero-order hold of desired (q, qd)
WSG_FORCE = 40.0     # grip force limit (N)


class DualArmSim:
    def __init__(self, cup_xy: dict, meshcat=None, cup_specs=None, gripper="tip"):
        from .task import STANDARD
        self.cup_xy = dict(cup_xy)
        self.cup_specs = {c: (cup_specs or {}).get(c, STANDARD) for c in cup_xy}
        self.scene = build_scene(cup_xy, meshcat, cup_specs=cup_specs, gripper=gripper)
        self.plant = self.scene.plant
        self.meshcat = meshcat
        self.simulator = Simulator(self.scene.diagram)
        self.context = self.simulator.get_mutable_context()
        self.pctx = self.plant.GetMyMutableContextFromRoot(self.context)
        self.q_cmd = {a: Q_HOME[a].copy() for a in ARM_NAMES}
        self.wsg_cmd = {a: WSG_OPEN for a in ARM_NAMES}
        for a in ARM_NAMES:
            self.plant.SetPositions(self.pctx, self.scene.arm_models[a], Q_HOME[a])
        for name, (x, y) in cup_xy.items():
            self.plant.SetFreeBodyPose(self.pctx, self.plant.GetBodyByName("cup", self.model(name)),
                                       RigidTransform([x, y, self.cup_specs[name].height / 2 + 1e-3]))
        self._fix_inputs()
        self.simulator.Initialize()

    def cup_spec(self, cup):
        return self.cup_specs[cup]

    def model(self, cup):
        return self.plant.GetModelInstanceByName(cup)

    # ---- low-level command plumbing -------------------------------------------------
    def _fix_inputs(self, traj=None, t=0.0, arm=None):
        d = self.scene.diagram
        for a in ARM_NAMES:
            if traj is not None and a == arm:
                tt = min(t, traj.end_time())
                q, qd = traj.value(tt).flatten(), traj.derivative(1).value(tt).flatten()
                self.q_cmd[a] = q
            else:
                q, qd = self.q_cmd[a], np.zeros(7)
            d.GetInputPort(f"{a}_arm_desired_state").FixValue(
                self.context, np.concatenate([q, qd]))
            d.GetInputPort(f"{a}_wsg_position").FixValue(self.context, [self.wsg_cmd[a]])
            d.GetInputPort(f"{a}_wsg_force_limit").FixValue(self.context, [WSG_FORCE])

    def _advance(self, duration, arm=None, traj=None):
        t0 = self.context.get_time()
        n = max(1, int(round(duration / CMD_DT)))
        for i in range(1, n + 1):
            self._fix_inputs(traj, i * CMD_DT, arm)
            self.simulator.AdvanceTo(t0 + i * CMD_DT)

    # ---- public API -----------------------------------------------------------------
    @property
    def time(self):
        return self.context.get_time()

    def follow(self, arm, traj):
        """Execute a joint trajectory on `arm` (other arm and grippers hold)."""
        self._advance(traj.end_time(), arm, traj)
        self._advance(0.15)  # settle

    def set_gripper(self, arm, width, duration=0.8):
        self.wsg_cmd[arm] = width
        self._advance(duration)

    def hold(self, duration):
        self._advance(duration)

    def q(self, arm):
        return self.plant.GetPositions(self.pctx, self.scene.arm_models[arm])

    def cup_pose(self, cup) -> RigidTransform:
        return self.plant.EvalBodyPoseInWorld(self.pctx, self.plant.GetBodyByName("cup", self.model(cup)))

    def finger_width(self, arm):
        q = self.plant.GetPositions(self.pctx, self.scene.wsg_models[arm])
        return float(q[1] - q[0])
