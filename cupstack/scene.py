"""Scene construction: two KUKA iiwa7 arms + Schunk WSG-50 grippers + table + cups.

World frame: z up, table top at z = 0. The "left" arm is mounted at y = -ARM_Y and
the "right" arm at y = +ARM_Y; both face the middle of the table.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pydrake.all import (
    AddMultibodyPlantSceneGraph, ContactModel, DiagramBuilder,
    InverseDynamicsController, MultibodyPlant, Parser, RigidTransform, RollPitchYaw,
    RotationMatrix, SchunkWsgPositionController,
    MeshcatVisualizer, MeshcatVisualizerParams, Role, FixedOffsetFrame,
    CameraInfo, ClippingRange, ColorRenderCamera, DepthRange, DepthRenderCamera, MakeRenderEngineVtk,
    RenderCameraCore, RenderEngineVtkParams, RgbdSensor, SceneGraph,
)

MODELS = Path(__file__).parent / "models"
IIWA_URL = "package://drake_models/iiwa_description/sdf/iiwa7_with_box_collision.sdf"
WSG_URL = "package://drake_models/wsg_50_description/sdf/schunk_wsg_50_with_tip.sdf"
WSG_WELDED_URL = "package://drake_models/wsg_50_description/sdf/schunk_wsg_50_welded_fingers.sdf"

# ---- geometry constants -------------------------------------------------------------
CUP_RADIUS = 0.04
CUP_HEIGHT = 0.09
ARM_Y = 0.50                      # arm bases at (0, +-ARM_Y)
ARM_NAMES = ("left", "right")
ARM_BASE = {                      # world pose of each arm base
    "left": RigidTransform(RotationMatrix.MakeZRotation(np.pi / 2), [0.0, -ARM_Y, 0.0]),
    "right": RigidTransform(RotationMatrix.MakeZRotation(-np.pi / 2), [0.0, ARM_Y, 0.0]),
}
# link7 -> WSG body (from the manipulation course), and WSG body -> grasp frame G.
# G: origin between fingertips, +z = approach (body +y), +x = finger closing axis (body x).
X_7_WSG = RigidTransform(RollPitchYaw(np.pi / 2, 0, np.pi / 2), [0, 0, 0.114])
X_WSG_G = RigidTransform(
    RotationMatrix(np.column_stack([[1, 0, 0], [0, 0, -1], [0, 1, 0]])), [0, 0.11, 0])
# Tucked home configuration: hand pointing down at (0.3, -/+0.2, 0.3). The right arm is
# the mirror image (about the x-z plane) of the left one.
_Q_HOME_LEFT = np.array([-0.47, 0.126, -0.336, -1.791, 0.035, 1.232, -0.81])
Q_HOME = {"left": _Q_HOME_LEFT, "right": _Q_HOME_LEFT * np.array([-1, 1, -1, 1, -1, 1, -1])}
# Hand yaw at home (top-down, fingers closing along world x): left = pi, right = 0.
HOME_YAW = {"left": np.pi, "right": 0.0}
WSG_OPEN, WSG_CLOSED = 0.10, 0.0


@dataclass
class Scene:
    diagram: object
    plant: MultibodyPlant
    scene_graph: object
    meshcat: object
    arm_models: dict = field(default_factory=dict)
    wsg_models: dict = field(default_factory=dict)
    cup_names: list = field(default_factory=list)


def _controller_plant(arm: str):
    """Arm-only plant (hand welded) used by the inverse-dynamics controller and IK."""
    plant = MultibodyPlant(0.0)
    parser = Parser(plant)
    iiwa = parser.AddModelsFromUrl(IIWA_URL)[0]
    wsg = parser.AddModelsFromUrl(WSG_WELDED_URL)[0]
    plant.WeldFrames(plant.world_frame(), plant.GetFrameByName("iiwa_link_0", iiwa),
                     ARM_BASE[arm])
    plant.WeldFrames(plant.GetFrameByName("iiwa_link_7", iiwa),
                     plant.GetFrameByName("body", wsg), X_7_WSG)
    plant.AddFrame(FixedOffsetFrame("G", plant.GetFrameByName("body", wsg), X_WSG_G))
    plant.Finalize()
    return plant, iiwa


CAM_EYE, CAM_TARGET, CAM_SIZE = (1.15, 0.0, 0.85), (0.35, 0.0, 0.08), (320, 240)


def _camera_pose():
    """World pose of a camera at CAM_EYE looking at CAM_TARGET (Drake: +x right, +y down, +z forward)."""
    z = np.array(CAM_TARGET) - np.array(CAM_EYE)
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return RigidTransform(RotationMatrix(np.column_stack([x, y, z])), list(CAM_EYE))


def build_scene(cup_xy: dict, meshcat=None, time_step: float = 1e-3, camera: bool = False) -> Scene:
    """cup_xy: {cup_name: (x, y)} initial positions of the cups, resting on the table."""
    builder = DiagramBuilder()
    plant, sg = AddMultibodyPlantSceneGraph(builder, time_step)
    parser = Parser(plant)

    table = parser.AddModels(str(MODELS / "table.sdf"))[0]
    plant.WeldFrames(plant.world_frame(), plant.GetFrameByName("table", table))

    scene = Scene(None, plant, sg, meshcat)
    for arm in ARM_NAMES:
        iiwa = parser.AddModelsFromUrl(IIWA_URL)[0]
        plant.RenameModelInstance(iiwa, f"iiwa_{arm}")
        wsg = parser.AddModelsFromUrl(WSG_URL)[0]
        plant.RenameModelInstance(wsg, f"wsg_{arm}")
        plant.WeldFrames(plant.world_frame(), plant.GetFrameByName("iiwa_link_0", iiwa),
                         ARM_BASE[arm])
        plant.WeldFrames(plant.GetFrameByName("iiwa_link_7", iiwa),
                         plant.GetFrameByName("body", wsg), X_7_WSG)
        scene.arm_models[arm], scene.wsg_models[arm] = iiwa, wsg

    for name in cup_xy:
        m = parser.AddModels(str(MODELS / "cup.sdf"))[0]
        plant.RenameModelInstance(m, name)
        scene.cup_names.append(name)

    plant.set_contact_model(ContactModel.kHydroelasticWithFallback)
    plant.Finalize()

    for arm in ARM_NAMES:
        iiwa, wsg = scene.arm_models[arm], scene.wsg_models[arm]
        # ---- arm: inverse dynamics (PD + gravity/inertia comp.) tracking (q, qd) -------
        cplant, _ = _controller_plant(arm)
        kp, kd = np.full(7, 600.0), np.full(7, 80.0)
        idc = builder.AddSystem(InverseDynamicsController(cplant, kp, np.zeros(7), kd, False))
        idc.set_name(f"idc_{arm}")
        builder.Connect(plant.get_state_output_port(iiwa), idc.get_input_port_estimated_state())
        builder.Connect(idc.get_output_port_control(), plant.get_actuation_input_port(iiwa))
        # ---- gripper: Schunk WSG position controller ---------------------------------
        wsg_ctrl = builder.AddSystem(SchunkWsgPositionController())
        wsg_ctrl.set_name(f"wsg_ctrl_{arm}")
        builder.Connect(plant.get_state_output_port(wsg), wsg_ctrl.get_state_input_port())
        builder.Connect(wsg_ctrl.get_generalized_force_output_port(),
                        plant.get_actuation_input_port(wsg))
        # Export command inputs / measurement outputs
        builder.ExportInput(idc.get_input_port_desired_state(), f"{arm}_arm_desired_state")
        builder.ExportInput(wsg_ctrl.get_desired_position_input_port(), f"{arm}_wsg_position")
        builder.ExportInput(wsg_ctrl.get_force_limit_input_port(), f"{arm}_wsg_force_limit")

    if camera:   # needs EGL (apt: libegl1 libgl1-mesa-dri) for Drake's offscreen renderer
        sg.AddRenderer("vtk", MakeRenderEngineVtk(RenderEngineVtkParams()))
        w, h = CAM_SIZE
        core = RenderCameraCore("vtk", CameraInfo(width=w, height=h, fov_y=np.radians(50)),
                                ClippingRange(0.05, 6.0), RigidTransform())
        sensor = builder.AddSystem(RgbdSensor(SceneGraph.world_frame_id(), _camera_pose(),
                                              ColorRenderCamera(core, False),
                                              DepthRenderCamera(core, DepthRange(0.05, 6.0))))
        builder.Connect(sg.get_query_output_port(), sensor.query_object_input_port())
        builder.ExportOutput(sensor.color_image_output_port(), "camera_color")

    if meshcat is not None:
        MeshcatVisualizer.AddToBuilder(builder, sg, meshcat,
                                       MeshcatVisualizerParams(role=Role.kIllustration))
    scene.diagram = builder.Build()
    return scene
