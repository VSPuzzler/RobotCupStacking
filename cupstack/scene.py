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


GRIPPERS = ("tip", "pad")
_PAD_PROPS = ("<drake:proximity_properties><drake:rigid_hydroelastic/>"
              "<drake:mu_dynamic>1.0</drake:mu_dynamic><drake:mu_static>1.0</drake:mu_static>"
              "</drake:proximity_properties>")


def _wsg_pad_sdf(parser):
    """The WSG model touches objects through four 1 mm spheres per finger; on a cylinder
    only one of them makes contact, so a pinched cup pivots freely about the finger axis
    and swings on long carries. The "pad" variant removes the spheres and makes the finger
    boxes rigid-hydroelastic, so the cup is held over a contact patch instead."""
    import re
    text = Path(parser.package_map().ResolveUrl(WSG_URL)).read_text()
    text = re.sub(r'<collision name="(left|right)_(top|bottom|left|right)">.*?</collision>', "",
                  text, flags=re.S)
    text = text.replace("<box>\n            <size>0.012 0.082 0.02</size>\n          </box>\n        </geometry>",
                        "<box>\n            <size>0.012 0.082 0.02</size>\n          </box>\n        </geometry>"
                        + _PAD_PROPS)
    if text.count(_PAD_PROPS) != 2:
        raise RuntimeError("unexpected WSG SDF layout; cannot build pad fingers")
    if 'xmlns:drake' not in text:
        text = text.replace("<sdf ", '<sdf xmlns:drake="http://drake.mit.edu" ', 1)
    return text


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


def build_scene(cup_xy: dict, meshcat=None, time_step: float = 1e-3, cup_specs=None,
                gripper: str = "tip") -> Scene:
    """cup_xy: {cup_name: (x, y)} initial positions of the cups, resting on the table.
    cup_specs: optional {cup_name: task.CupSpec}; default is the standard cup.sdf.
    gripper: "tip" (stock WSG point-contact tips) or "pad" (see _wsg_pad_sdf)."""
    if gripper not in GRIPPERS:
        raise ValueError(f"gripper must be one of {GRIPPERS}")
    builder = DiagramBuilder()
    plant, sg = AddMultibodyPlantSceneGraph(builder, time_step)
    parser = Parser(plant)

    table = parser.AddModels(str(MODELS / "table.sdf"))[0]
    plant.WeldFrames(plant.world_frame(), plant.GetFrameByName("table", table))

    scene = Scene(None, plant, sg, meshcat)
    for arm in ARM_NAMES:
        iiwa = parser.AddModelsFromUrl(IIWA_URL)[0]
        plant.RenameModelInstance(iiwa, f"iiwa_{arm}")
        if gripper == "pad":
            wsg = parser.AddModelsFromString(_wsg_pad_sdf(parser), "sdf")[0]
        else:
            wsg = parser.AddModelsFromUrl(WSG_URL)[0]
        plant.RenameModelInstance(wsg, f"wsg_{arm}")
        plant.WeldFrames(plant.world_frame(), plant.GetFrameByName("iiwa_link_0", iiwa),
                         ARM_BASE[arm])
        plant.WeldFrames(plant.GetFrameByName("iiwa_link_7", iiwa),
                         plant.GetFrameByName("body", wsg), X_7_WSG)
        scene.arm_models[arm], scene.wsg_models[arm] = iiwa, wsg

    for name in cup_xy:
        if cup_specs and name in cup_specs:
            from .task import cup_sdf
            m = parser.AddModelsFromString(cup_sdf(cup_specs[name]), "sdf")[0]
        else:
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

    if meshcat is not None:
        MeshcatVisualizer.AddToBuilder(builder, sg, meshcat,
                                       MeshcatVisualizerParams(role=Role.kIllustration))
    scene.diagram = builder.Build()
    return scene
