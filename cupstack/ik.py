"""Collision-aware inverse kinematics for the two iiwa7 + WSG arms.

One shared kinematic model holds both arms (hands with welded fingers) and the table.
Solves for one arm's joints while the other arm is held fixed, with a minimum-distance
constraint covering self-collision, arm-arm and arm-table.
"""
import numpy as np
from pydrake.all import (
    AddMultibodyPlantSceneGraph, DiagramBuilder, FixedOffsetFrame, InverseKinematics,
    Parser, PiecewisePolynomial, RigidTransform, RotationMatrix, Solve,
)

from .scene import (
    ARM_BASE, ARM_NAMES, IIWA_URL, MODELS, Q_HOME, WSG_WELDED_URL, X_7_WSG, X_WSG_G,
)

MAX_JUMP = 0.8       # largest joint change (rad) accepted between consecutive path waypoints
MIN_DIST = 0.002     # required clearance between collision geometries (m); the iiwa box
                     # collision model has ~7 mm between links 5 and 7 in typical poses


def top_down_pose(xyz, yaw=np.pi):
    """Grasp-frame pose with approach axis = -z_world. The finger-closing axis is world
    +/-x (yaw = 0 or pi); the arms' home hand orientation is yaw = pi."""
    R = RotationMatrix.MakeZRotation(yaw) @ RotationMatrix(
        np.column_stack([[1, 0, 0], [0, -1, 0], [0, 0, -1]]))
    return RigidTransform(R, np.asarray(xyz, dtype=float))


class DualArmIK:
    def __init__(self):
        b = DiagramBuilder()
        self.plant, sg = AddMultibodyPlantSceneGraph(b, 0.0)
        parser = Parser(self.plant)
        table = parser.AddModels(str(MODELS / "table.sdf"))[0]
        self.plant.WeldFrames(self.plant.world_frame(), self.plant.GetFrameByName("table", table))
        self.iiwa, self.G, self.start = {}, {}, {}
        for arm in ARM_NAMES:
            iiwa = parser.AddModelsFromUrl(IIWA_URL)[0]
            self.plant.RenameModelInstance(iiwa, f"iiwa_{arm}")
            wsg = parser.AddModelsFromUrl(WSG_WELDED_URL)[0]
            self.plant.RenameModelInstance(wsg, f"wsg_{arm}")
            self.plant.WeldFrames(self.plant.world_frame(),
                                  self.plant.GetFrameByName("iiwa_link_0", iiwa), ARM_BASE[arm])
            body = self.plant.GetFrameByName("body", wsg)
            self.plant.WeldFrames(self.plant.GetFrameByName("iiwa_link_7", iiwa), body, X_7_WSG)
            self.G[arm] = self.plant.AddFrame(FixedOffsetFrame(f"G_{arm}", body, X_WSG_G))
            self.iiwa[arm] = iiwa
        self.plant.Finalize()
        for arm in ARM_NAMES:
            self.start[arm] = self.plant.GetJointByName("iiwa_joint_1", self.iiwa[arm]).position_start()
        self.diagram = b.Build()
        self.ctx = self.diagram.CreateDefaultContext()
        self.pctx = self.plant.GetMyMutableContextFromRoot(self.ctx)
        self.sg_ctx = sg.GetMyContextFromRoot(self.ctx)

    def _idx(self, arm):
        return slice(self.start[arm], self.start[arm] + 7)

    def fk(self, arm, q) -> RigidTransform:
        self.plant.SetPositions(self.pctx, self.iiwa[arm], np.asarray(q))
        return self.plant.CalcRelativeTransform(self.pctx, self.plant.world_frame(), self.G[arm])

    def solve(self, arm, X_WG, q_seed, q_other, pos_tol=5e-4, rot_tol=0.01, min_dist=MIN_DIST,
              max_jump=None):
        """Retry ladder: nominal -> looser tolerances -> re-seeded from the home pose.
        With max_jump, a solution whose largest joint change from q_seed exceeds it is
        rejected (a re-seeded solve can land in another IK branch)."""
        for seed, pt, rt in ((q_seed, pos_tol, rot_tol), (q_seed, 2 * pos_tol, 3 * rot_tol),
                             (Q_HOME[arm], 2 * pos_tol, 3 * rot_tol)):
            q = self._solve_once(arm, X_WG, seed, q_other, pt, rt, min_dist, q_seed)
            if q is not None and (max_jump is None or np.max(np.abs(q - q_seed)) <= max_jump):
                return q
        return None

    def _solve_once(self, arm, X_WG, q_guess, q_other, pos_tol, rot_tol, min_dist, q_ref):
        other = ARM_NAMES[1 - ARM_NAMES.index(arm)]
        self.plant.SetPositions(self.pctx, self.iiwa[other], np.asarray(q_other))
        self.plant.SetPositions(self.pctx, self.iiwa[arm], np.asarray(q_guess))
        ik = InverseKinematics(self.plant, self.pctx)
        qv = ik.q()
        prog = ik.prog()
        # hold the other arm fixed
        prog.AddBoundingBoxConstraint(q_other, q_other, qv[self._idx(other)])
        p = X_WG.translation()
        ik.AddPositionConstraint(self.G[arm], np.zeros(3), self.plant.world_frame(),
                                 p - pos_tol, p + pos_tol)
        ik.AddOrientationConstraint(self.plant.world_frame(), X_WG.rotation(), self.G[arm],
                                    RotationMatrix(), rot_tol)
        if min_dist is not None:
            ik.AddMinimumDistanceLowerBoundConstraint(min_dist, 0.03)
        qa = qv[self._idx(arm)]
        prog.AddQuadraticErrorCost(np.eye(7), np.asarray(q_ref), qa)
        guess = np.zeros(self.plant.num_positions())
        guess[self._idx(arm)] = q_guess
        guess[self._idx(other)] = q_other
        prog.SetInitialGuess(qv, guess)
        res = Solve(prog)
        return res.GetSolution(qa) if res.is_success() else None


_SHARED = None


def shared_ik() -> DualArmIK:
    global _SHARED
    if _SHARED is None:
        _SHARED = DualArmIK()
    return _SHARED


def cartesian_path(arm, X_goal: RigidTransform, q_start, q_other, step=0.02, min_dist=MIN_DIST):
    """Straight-line (orientation slerped) joint waypoints from FK(q_start) to X_goal,
    each IK-seeded from the previous one. Returns [q_start, ..., q_goal] or None."""
    ik = shared_ik()
    X0 = ik.fk(arm, q_start)
    dist = np.linalg.norm(X_goal.translation() - X0.translation())
    n = max(1, int(np.ceil(dist / step)))
    qs = [np.asarray(q_start, dtype=float)]
    for i in range(1, n + 1):
        a = i / n
        quat = X0.rotation().ToQuaternion().slerp(a, X_goal.rotation().ToQuaternion())
        X = RigidTransform(RotationMatrix(quat),
                           (1 - a) * X0.translation() + a * X_goal.translation())
        # A 2 cm Cartesian step needs far less than 0.8 rad per joint; anything larger is
        # an IK branch switch that would whip the arm (and fling a held cup).
        q = ik.solve(arm, X, qs[-1], q_other, min_dist=min_dist, max_jump=MAX_JUMP)
        if q is None:
            return None
        qs.append(q)
    return qs


def joint_trajectory(qs, v_scale=0.5, min_seg=0.05, vmax=None):
    """Smooth joint trajectory through waypoints qs with zero start/end velocity.
    Segment durations come from the max joint displacement vs. v_scale * velocity limit."""
    qs = np.array(qs)
    vmax = np.full(7, 1.7) if vmax is None else vmax
    if len(qs) == 1:
        qs = np.vstack([qs[0], qs[0]])
    dt = np.maximum(np.max(np.abs(np.diff(qs, axis=0)) / (v_scale * vmax), axis=1), min_seg)
    t = np.concatenate([[0], np.cumsum(dt)])
    if len(qs) == 2:
        return PiecewisePolynomial.CubicHermite(t, qs.T, np.zeros((7, 2)))
    return PiecewisePolynomial.CubicWithContinuousSecondDerivatives(
        t, qs.T, np.zeros(7), np.zeros(7))
