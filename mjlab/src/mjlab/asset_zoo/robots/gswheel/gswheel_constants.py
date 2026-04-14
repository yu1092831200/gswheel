"""Gensong GSWheel MJCF and articulation for mjlab.

Layout matches Unitree assets: ``xmls/mjcf/gs_mjlab.xml`` and ``xmls/assets/*.STL``.

Override the MJCF path with env ``GSWHEEL_MJCF`` (absolute path).

Wheel joints: ``joint_(left|right)_wheel_[12]``. **Drive wheels** (velocity actuators):
``joint_left_wheel_1``, ``joint_right_wheel_1``. **Auxiliary** ``joint_*_wheel_2`` are
passive hinges in MJCF (no actuators); their collision geoms are **disabled** so they do
not contact the ground in sim (two-wheel / differential-drive nominal).

Legs (policy position actions): 10-DoF ``joint_(left|right)_leg_[1-5]``.
Arms + waist are held with position actuators at defaults. ``joint_head`` has **no**
mjlab actuator (passive hinge; MJCF damping / friction only).

**Poses:** ``xmls/mjcf/pose.yaml`` is the **four-wheel** reference (``joint_*_leg_5``
at ±80° limits). ``GSWHEEL_DEFAULT_JOINT_POS`` matches that pose for entity defaults
and leg position-action / observation reference (leg_4/leg_5 use these defaults on
reset; no extra random spread).
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg, BuiltinVelocityActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.os import update_assets
from mjlab.utils.spec_config import CollisionCfg

##
# MJCF and assets (same pattern as ``unitree_go1/go1_constants.py``).
##

GSWHEEL_XML: Path = (
  MJLAB_SRC_PATH / "asset_zoo" / "robots" / "gswheel" / "xmls" / "mjcf" / "gs.xml"
)

_WHEEL_JOINT_RE = re.compile(r"^joint_(left|right)_wheel_[12]$")

# All wheel hinges in MJCF (spec validation + kinematics); only drive subset has actuators.
GSWHEEL_WHEEL_JOINT_ORDER: tuple[str, ...] = (
  "joint_left_wheel_1",
  "joint_right_wheel_1",
  "joint_left_wheel_2",
  "joint_right_wheel_2",
)
GSWHEEL_DRIVE_WHEEL_JOINTS: tuple[str, ...] = (
  "joint_left_wheel_1",
  "joint_right_wheel_1",
)
GSWHEEL_AUX_WHEEL_JOINTS: tuple[str, ...] = (
  "joint_left_wheel_2",
  "joint_right_wheel_2",
)

# Policy wheel commands: raw ∈ [-1, 1] (PPO ``clip_actions``) × scale → rad/s at ``BuiltinVelocityActuator``.
# At r≈0.107 m, |ω|=9 rad/s → |v|≈0.96 m/s rim; lower than 12 to reduce jerky wheel commands.
GSWHEEL_WHEEL_JOINT_VEL_ACTION_SCALE_RAD_S: float = 9.0
GSWHEEL_WHEEL_JOINT_VEL_ACTION_SCALE: dict[str, float] = {
  j: GSWHEEL_WHEEL_JOINT_VEL_ACTION_SCALE_RAD_S for j in GSWHEEL_DRIVE_WHEEL_JOINTS
}

# Fresh PPO actor: last MLP bias indices for primary wheels (10 leg dims, then wheel_1 left/right).
GSWHEEL_ACTOR_PRIMARY_WHEEL_BIAS_INDICES: tuple[int, int] = (10, 11)
# Antisymmetric: same sign on both wheels encourages only forward/back; opposite signs seed
# differential drive (yaw) exploration from the first rollout.
GSWHEEL_ACTOR_PRIMARY_WHEEL_BIAS_LEFT_INIT: float = 0.05
GSWHEEL_ACTOR_PRIMARY_WHEEL_BIAS_RIGHT_INIT: float = -0.05

# Retracted leg_4 / leg_5 (``leg_5`` neutral) for DR between two-wheel-style tuck and full four-wheel.
GSWHEEL_LEG45_RETRACTED_JOINT_POS: dict[str, float] = {
  "joint_left_leg_4": 0.0,
  "joint_left_leg_5": 0.0,
  "joint_right_leg_4": 0.0,
  "joint_right_leg_5": 0.0,
}

# Four-wheel reference (matches ``xmls/mjcf/pose.yaml``): leg_5 at ±limit, aux “open”.
GSWHEEL_FOUR_WHEEL_NOMINAL_JOINT_POS: dict[str, float] = {
  "joint_head": 0.0,
  "joint_left_arm_1": 0.0,
  "joint_right_arm_1": 0.0,
  "joint_left_arm_2": 0.0,
  "joint_right_arm_2": 0.0,
  "joint_left_arm_3": 0.0,
  "joint_right_arm_3": 0.0,
  "joint_left_arm_4": 0.0,
  "joint_right_arm_4": 0.0,
  "joint_left_arm_5": 0.0,
  "joint_right_arm_5": 0.0,
  "joint_waist1": 0.0,
  "joint_waist2": 0.0,
  "joint_left_leg_1": 0.0,
  "joint_right_leg_1": 0.0,
  "joint_left_leg_2": 0.0,
  "joint_right_leg_2": 0.0,
  "joint_left_leg_3": -0.035,
  "joint_right_leg_3": 0.035,
  "joint_left_leg_4": 0,  #0.698
  "joint_right_leg_4": 0,  #-0.698
  "joint_left_leg_5": 0,  #-1.39626340159546
  "joint_right_leg_5": 0,  #1.39626340159546
  "joint_left_wheel_1": 0.0,
  "joint_right_wheel_1": 0.0,
  "joint_left_wheel_2": 0.0,
  "joint_right_wheel_2": 0.0,
}

# Spawn / entity default = four-wheel nominal (same entries as ``pose.yaml``).
GSWHEEL_DEFAULT_JOINT_POS: dict[str, float] = dict(GSWHEEL_FOUR_WHEEL_NOMINAL_JOINT_POS)

# Position-actuated holds only (excludes ``joint_head`` — no BuiltinPosition on head).
GSWHEEL_HOLD_JOINT_NAMES = (
  "joint_left_arm_1",
  "joint_left_arm_2",
  "joint_left_arm_3",
  "joint_left_arm_4",
  "joint_left_arm_5",
  "joint_right_arm_1",
  "joint_right_arm_2",
  "joint_right_arm_3",
  "joint_right_arm_4",
  "joint_right_arm_5",
  "joint_waist1",
  "joint_waist2",
)

GSWHEEL_LEG_JOINT_NAMES = (
  "joint_left_leg_1",
  "joint_left_leg_2",
  "joint_left_leg_3",
  "joint_left_leg_4",
  "joint_left_leg_5",
  "joint_right_leg_1",
  "joint_right_leg_2",
  "joint_right_leg_3",
  "joint_right_leg_4",
  "joint_right_leg_5",
)

# Hold + legs + passive head (everything except wheel hinges) — joint limits / penalties.
GSWHEEL_NONWHEEL_JOINT_NAMES: tuple[str, ...] = (
  ("joint_head",) + GSWHEEL_HOLD_JOINT_NAMES + GSWHEEL_LEG_JOINT_NAMES
)

# ``re.fullmatch`` against MuJoCo joint names.
GSWHEEL_WHEEL_JOINT_RE = r"joint_(left|right)_wheel_[12]"

# Primary drive wheel collision cylinder in ``gs_mjlab.xml`` (geom size, m): radius × half-length.
GSWHEEL_PRIMARY_WHEEL_RADIUS_M = 0.107
# Auxiliary wheel cylinder radius in ``gs_mjlab.xml`` (``left_wheel_2`` / ``right_wheel_2``).
GSWHEEL_AUX_WHEEL_RADIUS_M = 0.075
# Training: primary pair world xy distance floor below nominal (~0.355 m). Stricter than bare
# collision (2*r+margin) so policies do not collapse stance to ~0.29 m for balance.
GSWHEEL_PRIMARY_WHEEL_PAIR_MIN_SEPARATION_XY_M = 0.328
# Auxiliary pair: penalize squeeze below ~nominal−2 cm; nominal body-body xy ~0.151 m.
GSWHEEL_AUX_WHEEL_PAIR_MIN_SEPARATION_XY_M = 0.138
# Legacy: previously used as a loose max so only “too close” mattered. Prefer
# ``GSWHEEL_*_FEET_DISTANCE_MAX_M`` for band shaping.
GSWHEEL_WHEEL_PAIR_FEET_DISTANCE_MAX_RELAXED_M = 10.0
# Soft minimum world-frame xy distance between primary wheel body origins (legacy / notes).
GSWHEEL_PRIMARY_WHEELS_MIN_XY_DISTANCE_M = 2.0 * GSWHEEL_PRIMARY_WHEEL_RADIUS_M + 0.018
# Soft upper band for spacing reward (nominal stance + outward splay).
GSWHEEL_PRIMARY_WHEELS_MAX_XY_DISTANCE_M = 0.56
# Minimum base-frame lateral span ``y(left_wheel_1) - y(right_wheel_1)`` (m). Catches
# leg crossing / scissor poses where world xy distance can still look wide.
GSWHEEL_PRIMARY_WHEELS_MIN_LATERAL_SPAN_B_M = 0.205

# World-frame ``sqrt((dx)^2+(dy)^2)`` between ``left_wheel_1`` / ``right_wheel_1`` body origins at
# default leg pose on ``gs_mjlab.xml`` (~0.355 m).
GSWHEEL_PRIMARY_WHEELS_NOMINAL_XY_DISTANCE_M = 0.355
# Reference band (m) around nominal; flat velocity MDP no longer penalizes with ``feet_distance_isaac``
# so policies can learn stance for walking / turning—use ``d_primary`` / ``d_aux`` metrics when tuning.
GSWHEEL_PRIMARY_FEET_DISTANCE_MIN_M = 0.330
GSWHEEL_PRIMARY_FEET_DISTANCE_MAX_M = 0.380

# Auxiliary pair: world-frame xy distance between ``left_wheel_2`` / ``right_wheel_2`` body
# origins (nominal mount spacing ~0.086 m in ``y`` only; combined with leg geometry ~0.15 m).
GSWHEEL_AUX_FEET_DISTANCE_MIN_M = 0.125
GSWHEEL_AUX_FEET_DISTANCE_MAX_M = 0.185

# --- Hardware-aligned PD (same ordering as deployment ``joints_kp`` / ``joints_kd``) ---
# ``effort_limit``: max |τ| from bundled ``xmls/mjcf/gs.xml`` ``<motor ctrlrange="±…">`` (~399--425).

# Upper body / waist: position hold at default pose.
_HOLD_ACTUATORS = (
  BuiltinPositionActuatorCfg(
    target_names_expr=(
      "joint_left_arm_1",
      "joint_left_arm_2",
      "joint_right_arm_1",
      "joint_right_arm_2",
    ),
    stiffness=535.0,
    damping=53.5,
    effort_limit=107.0,
  ),
  BuiltinPositionActuatorCfg(
    target_names_expr=(
      "joint_left_arm_3",
      "joint_left_arm_4",
      "joint_right_arm_3",
      "joint_right_arm_4",
    ),
    stiffness=245.0,
    damping=24.5,
    effort_limit=49.0,
  ),
  BuiltinPositionActuatorCfg(
    target_names_expr=("joint_left_arm_5", "joint_right_arm_5"),
    stiffness=67.5,
    damping=6.75,
    effort_limit=13.5,
  ),
  BuiltinPositionActuatorCfg(
    target_names_expr=("joint_waist1", "joint_waist2"),
    stiffness=665.0,
    damping=66.5,
    effort_limit=133.0,
  ),
)

# Legs: RL position targets (grouped by shared kp/kd).
_LEG_ACTUATORS = (
  BuiltinPositionActuatorCfg(
    target_names_expr=(
      "joint_left_leg_1",
      "joint_left_leg_2",
      "joint_right_leg_1",
      "joint_right_leg_2",
    ),
    stiffness=665.0,
    damping=66.5,
    effort_limit=133.0,
  ),
  BuiltinPositionActuatorCfg(
    target_names_expr=(
      "joint_left_leg_3",
      "joint_left_leg_4",
      "joint_left_leg_5",
      "joint_right_leg_3",
      "joint_right_leg_4",
      "joint_right_leg_5",
    ),
    # Same as leg_3/4 so leg_5 holds the retracted (0 rad) default as firmly as the knee.
    stiffness=1335.0,
    damping=133.5,
    effort_limit=267.0,
  ),
)

# ``Entity.actuators`` index of each leg BuiltinPosition group (after 5 hold groups).
GSWHEEL_NUM_HOLD_ACTUATOR_GROUPS: int = len(_HOLD_ACTUATORS)
GSWHEEL_NUM_LEG_ACTUATOR_GROUPS: int = len(_LEG_ACTUATORS)
GSWHEEL_LEG_ACTUATOR_IDS: tuple[int, ...] = tuple(
  range(GSWHEEL_NUM_HOLD_ACTUATOR_GROUPS, GSWHEEL_NUM_HOLD_ACTUATOR_GROUPS + GSWHEEL_NUM_LEG_ACTUATOR_GROUPS)
)

# Drive-wheel velocity actuators: match bundled ``xmls/mjcf/gs.xml``.
# - ``kv``: commented ``<velocity ... kv="2"/>`` for ``joint_*_wheel_1`` (lines ~397--398).
# - Torque limit: ``<motor ... ctrlrange="-7 7"/>`` for ``joint_*_wheel_1`` (lines ~427--428).
WHEEL_DAMPING = 2.0
WHEEL_EFFORT_LIMIT = 7.0

# Passive joint fields overwritten by ``BuiltinVelocityActuatorCfg`` on **drive** wheels only
# (``<default class="wheel">``, lines ~78--80). Auxiliary ``wheel_2`` joints stay MJCF-only.
GSWHEEL_DRIVE_WHEEL_JOINT_ARMATURE = 0.00471579801
GSWHEEL_DRIVE_WHEEL_JOINT_FRICTIONLOSS = 0.20134845122

# Heuristic action scale: 0.25 * nominal_torque / kp per leg joint.
_GSWHEEL_LEG_KP: dict[str, float] = {
  "joint_left_leg_1": 665.0,
  "joint_left_leg_2": 665.0,
  "joint_left_leg_3": 1335.0,
  "joint_left_leg_4": 1335.0,
  "joint_left_leg_5": 1335.0,
  "joint_right_leg_1": 665.0,
  "joint_right_leg_2": 665.0,
  "joint_right_leg_3": 1335.0,
  "joint_right_leg_4": 1335.0,
  "joint_right_leg_5": 1335.0,
}
# Max |τ| from ``gs.xml`` motors / builtin limits (leg_5 matched to leg_3/4 group).
_GSWHEEL_LEG_EFF_NOMINAL_NM: dict[str, float] = {
  "joint_left_leg_1": 133.0,
  "joint_left_leg_2": 133.0,
  "joint_left_leg_3": 267.0,
  "joint_left_leg_4": 267.0,
  "joint_left_leg_5": 267.0,
  "joint_right_leg_1": 133.0,
  "joint_right_leg_2": 133.0,
  "joint_right_leg_3": 267.0,
  "joint_right_leg_4": 267.0,
  "joint_right_leg_5": 267.0,
}
GSWHEEL_LEG_POS_ACTION_SCALE: dict[str, float] = {
  n: 0.25 * _GSWHEEL_LEG_EFF_NOMINAL_NM[n] / _GSWHEEL_LEG_KP[n] for n in GSWHEEL_LEG_JOINT_NAMES
}
# ``kp``-heuristic scale makes leg_4 tiny (~0.015 rad per ±1 action) so the policy cannot
# reconfigure stance during a rollout. Bump leg_4/5 so spread can track balance/velocity online.
GSWHEEL_LEG_POS_ACTION_SCALE["joint_left_leg_4"] = 0.18
GSWHEEL_LEG_POS_ACTION_SCALE["joint_right_leg_4"] = 0.18
# leg_5 shares leg_3/4 PD; keep action span moderate vs leg_4.
GSWHEEL_LEG_POS_ACTION_SCALE["joint_left_leg_5"] = 0.1
GSWHEEL_LEG_POS_ACTION_SCALE["joint_right_leg_5"] = 0.1

def gswheel_xml_path() -> Path:
  env = os.environ.get("GSWHEEL_MJCF")
  if env:
    return Path(env).expanduser().resolve()
  return GSWHEEL_XML


def get_assets(meshdir: str) -> dict[str, bytes]:
  """Load mesh binaries from ``xmls/assets`` (sibling of ``xmls/mjcf``)."""
  xml_path = gswheel_xml_path()
  assets: dict[str, bytes] = {}
  asset_root = xml_path.parent.parent / "assets"
  if not asset_root.is_dir():
    raise FileNotFoundError(
      f"GSWheel assets directory not found: {asset_root}\n"
      f"Expected STL meshes under xmls/assets/ (see Unitree Go1 layout)."
    )
  update_assets(assets, asset_root, meshdir)
  return assets


def _ordered_wheel_joint_names(spec: mujoco.MjSpec) -> tuple[str, ...]:
  found: set[str] = set()
  for jnt in spec.joints:
    if jnt.type == mujoco.mjtJoint.mjJNT_FREE:
      continue
    if _WHEEL_JOINT_RE.match(jnt.name):
      found.add(jnt.name)
  primary = ("joint_left_wheel_1", "joint_right_wheel_1")
  ordered = [n for n in primary if n in found]
  rest = sorted(n for n in found if n not in ordered)
  return tuple(ordered + rest)


def _add_wheel_sites_and_root_sensor(spec: mujoco.MjSpec) -> None:
  for body in spec.bodies:
    name = body.name
    if name in {
      "left_wheel_1",
      "right_wheel_1",
      "left_wheel_2",
      "right_wheel_2",
    }:
      site_name = f"{name}_foot"
      body.add_site(name=site_name, pos=[0.0, 0.0, -0.10], size=[0.01])
  spec.add_sensor(
    name="root_angmom",
    type=mujoco.mjtSensor.mjSENS_SUBTREEANGMOM,
    objtype=mujoco.mjtObj.mjOBJ_BODY,
    objname="body",
  )


def get_spec() -> mujoco.MjSpec:
  """Load GSWheel MJCF, attach assets, strip XML motors (replaced by builtins)."""
  xml_path = gswheel_xml_path()
  if not xml_path.is_file():
    raise FileNotFoundError(
      f"GSWheel MJCF not found: {xml_path}. Bundled default is {GSWHEEL_XML} or set GSWHEEL_MJCF."
    )
  spec = mujoco.MjSpec.from_file(str(xml_path))
  spec.assets = get_assets(spec.meshdir)
  for i in range(len(spec.actuators) - 1, -1, -1):
    spec.delete(spec.actuators[i])
  found = set(_ordered_wheel_joint_names(spec))
  expected = set(GSWHEEL_WHEEL_JOINT_ORDER)
  if found != expected:
    raise ValueError(
      f"GSWheel MJCF wheel joints {sorted(found)} do not match expected {sorted(expected)}. "
      f"If using a custom MJCF, align wheel hinge names or adjust GSWHEEL_WHEEL_JOINT_ORDER."
    )
  _add_wheel_sites_and_root_sensor(spec)
  return spec


get_gswheel_spec = get_spec


def gswheel_ordered_wheel_joints() -> tuple[str, ...]:
  return GSWHEEL_WHEEL_JOINT_ORDER


def gswheel_aux_wheel_joints() -> tuple[str, ...]:
  return GSWHEEL_AUX_WHEEL_JOINTS


def _init_state() -> EntityCfg.InitialStateCfg:
  # Use MJCF root body pose (no Python-side z override).
  spec = get_spec()
  root_body = next((b for b in spec.bodies if b.name == "body"), None)
  if root_body is None:
    raise ValueError("GSWheel MJCF must contain a root body named 'body'.")
  root_pos = tuple(float(x) for x in root_body.pos)
  return EntityCfg.InitialStateCfg(
    pos=root_pos,
    joint_pos=dict(GSWHEEL_DEFAULT_JOINT_POS),
    joint_vel={".*": 0.0},
  )


# Collision tuning (see ``CollisionCfg`` dict resolution: first matching regex wins).
#
# - **Friction**: not set here (``friction=None``) so each geom keeps MJCF values (e.g. wheel
#   ``friction="…"`` in ``gs.xml``). Training must not call ``dr.geom_friction`` on all geoms.
# - ``.*_wheel_1_collision`` (drive cylinders): ``margin=0.002`` (~terrain
#   plane margin in ``gs.xml``) to soften heavy-load penetration; ``solref=(0.006, 1.0)``
#   for a stiffer normal constraint than the common default timeconst ~0.02.
# - Leg / body / arm box, cylinder, sphere ``*_collision`` geoms: do **not** set margin or
#   solref here (resolved ``None`` → leave MJCF defaults, margin 0). Non-zero margin on
#   box-box with NATIVECCD is problematic in MJWarp.
#
# If occasional tunneling remains: raise ``SimulationCfg.mujoco.iterations``, or tune
# primary wheel collision / floor margin. Aux ``wheel_2`` collision is off (no ground contact).
GSWHEEL_COLLISION = CollisionCfg(
  geom_names_expr=(r".*_collision",),
  condim=3,
  friction=None,
  margin={r".*_wheel_1_collision": 0.002},
  solref={r".*_wheel_1_collision": (0.006, 1.0)},
)


def get_gswheel_robot_cfg() -> EntityCfg:

  wheel_actuators = (
    BuiltinVelocityActuatorCfg(
      target_names_expr=GSWHEEL_DRIVE_WHEEL_JOINTS,
      damping=WHEEL_DAMPING,
      effort_limit=WHEEL_EFFORT_LIMIT,
      armature=GSWHEEL_DRIVE_WHEEL_JOINT_ARMATURE,
      frictionloss=GSWHEEL_DRIVE_WHEEL_JOINT_FRICTIONLOSS,
    ),
  )
  articulation = EntityArticulationInfoCfg(
    actuators=_HOLD_ACTUATORS + _LEG_ACTUATORS + wheel_actuators,
    soft_joint_pos_limit_factor=0.9,
  )
  return EntityCfg(
    init_state=_init_state(),
    collisions=(GSWHEEL_COLLISION,),
    spec_fn=get_spec,
    articulation=articulation,
  )
