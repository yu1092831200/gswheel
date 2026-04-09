"""LimX / Tron wheel-foot (WF_TRON1A) MJCF and articulation for mjlab.

MJCF and meshes default to ``<tron>/tron1-mujoco-sim/robot-description/pointfoot/WF_TRON1A/``.
Override path with env ``TRON_WF_MJCF`` (absolute path to ``robot.xml``).
"""

from __future__ import annotations

import os
from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg, BuiltinVelocityActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.os import update_assets
from mjlab.utils.spec_config import CollisionCfg

##
# Paths
##


def _tron_workspace_root() -> Path:
  # .../tron/mjlab/src/mjlab/asset_zoo/robots/tron_wheelfoot/wf_tron_constants.py -> parents[6] == .../tron
  return Path(__file__).resolve().parents[6]


def _default_xml_path() -> Path:
  return (
    _tron_workspace_root()
    / "tron1-mujoco-sim"
    / "robot-description"
    / "pointfoot"
    / "WF_TRON1A"
    / "xml"
    / "robot.xml"
  )


def tron_wf_xml_path() -> Path:
  env = os.environ.get("TRON_WF_MJCF")
  if env:
    return Path(env).expanduser().resolve()
  return _default_xml_path()


def get_assets(xml_path: Path, meshdir: str) -> dict[str, bytes]:
  assets: dict[str, bytes] = {}
  update_assets(assets, xml_path.parent.parent / "meshes", meshdir)
  return assets


def get_spec() -> mujoco.MjSpec:
  """Load WF MJCF, attach meshes, strip XML ``motor`` actuators (replaced by builtins)."""
  xml_path = tron_wf_xml_path()
  if not xml_path.is_file():
    raise FileNotFoundError(
      f"Tron wheelfoot MJCF not found: {xml_path}. "
      "Set TRON_WF_MJCF to the path of robot.xml or place tron1-mujoco-sim next to mjlab."
    )
  spec = mujoco.MjSpec.from_file(str(xml_path))
  spec.assets = get_assets(xml_path, spec.meshdir)
  for i in range(len(spec.actuators) - 1, -1, -1):
    spec.delete(spec.actuators[i])

  # Sites for foot clearance / slip rewards (wheel contact patch, world-frame vel).
  for side in ("L", "R"):
    body = spec.body(f"wheel_{side}_Link")
    body.add_site(
      name=f"wheel_{side}_foot",
      pos=[0.0, 0.0, -0.127],
      size=[0.01],
    )

  # Match Unitree MJCF: subtree angular momentum for ``angular_momentum`` reward.
  spec.add_sensor(
    name="root_angmom",
    type=mujoco.mjtSensor.mjSENS_SUBTREEANGMOM,
    objtype=mujoco.mjtObj.mjOBJ_BODY,
    objname="base_Link",
  )
  return spec


##
# Actuators — match ``bipedal_locomotion/.../assets/config/wheelfoot_cfg.py`` (WHEELFOOT_CFG).
# Leg: ImplicitActuatorCfg stiffness=70, damping=4, effort_limit=80, velocity_limit=15 (USD-side).
# Wheel: stiffness=0, damping=0.8, effort_limit=80, friction=0.
##

LEG_STIFFNESS = 70.0
LEG_DAMPING = 4.0
LEG_EFFORT_LIMIT = 80.0

WHEEL_DAMPING = 0.8
WHEEL_EFFORT_LIMIT = 80.0

# Explicit joint order matches Isaac leg position command order.
LEG_JOINT_NAMES = (
  "abad_L_Joint",
  "abad_R_Joint",
  "hip_L_Joint",
  "hip_R_Joint",
  "knee_L_Joint",
  "knee_R_Joint",
)

TRON_LEG_ACTUATORS = (
  BuiltinPositionActuatorCfg(
    target_names_expr=LEG_JOINT_NAMES,
    stiffness=LEG_STIFFNESS,
    damping=LEG_DAMPING,
    effort_limit=LEG_EFFORT_LIMIT,
  ),
)

TRON_WHEEL_ACTUATORS = (
  BuiltinVelocityActuatorCfg(
    target_names_expr=("wheel_L_Joint", "wheel_R_Joint"),
    damping=WHEEL_DAMPING,
    effort_limit=WHEEL_EFFORT_LIMIT,
    frictionloss=0.0,
  ),
)

TRON_WF_ARTICULATION = EntityArticulationInfoCfg(
  actuators=TRON_LEG_ACTUATORS + TRON_WHEEL_ACTUATORS,
  soft_joint_pos_limit_factor=0.9,
)

##
# Initial pose — same as ``wheelfoot_cfg.py``: ``pos=(0.0, 0.0, 0.8 + 0.166)``, all joints 0.
##

ISAAC_WF_SPAWN_Z = 0.8 + 0.166

TRON_WF_INIT = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, ISAAC_WF_SPAWN_Z),
  joint_pos={
    "abad_L_Joint": 0.0,
    "abad_R_Joint": 0.0,
    "hip_L_Joint": 0.0,
    "hip_R_Joint": 0.0,
    "knee_L_Joint": 0.0,
    "knee_R_Joint": 0.0,
    "wheel_L_Joint": 0.0,
    "wheel_R_Joint": 0.0,
  },
  joint_vel={".*": 0.0},
)

# All collision geoms from MJCF (wheel + leg + base).
# MJCF default sets margin=0.001; mujoco_warp rejects non-zero margin with NATIVECCD
# (e.g. rough terrain vs base). Force zero for MJWarp compatibility.
TRON_WF_COLLISION = CollisionCfg(
  geom_names_expr=(r".*_collision", "base_collision"),
  condim=3,
  priority=1,
  friction=(0.6, 5e-3, 1e-4),
  margin=0.0,
)


def get_tron_wf_robot_cfg() -> EntityCfg:
  """Fresh EntityCfg for the Tron WF_TRON1A wheelfoot (floating base + 6 leg + 2 wheel DOF)."""
  return EntityCfg(
    init_state=TRON_WF_INIT,
    collisions=(TRON_WF_COLLISION,),
    spec_fn=get_spec,
    articulation=TRON_WF_ARTICULATION,
  )


# Isaac-style policy scale: 0.25 on leg position deltas; wheels use velocity scale 1.0 in env cfg.
TRON_LEG_POS_ACTION_SCALE: dict[str, float] = {}
for name in LEG_JOINT_NAMES:
  TRON_LEG_POS_ACTION_SCALE[name] = 0.25 * LEG_EFFORT_LIMIT / LEG_STIFFNESS
