"""Gensong GSWheel flat / rough velocity (same layout style as Unitree Go1 env_cfgs)."""

from __future__ import annotations

import math
from dataclasses import replace

from mjlab.asset_zoo.robots import (
  GSWHEEL_DRIVE_WHEEL_JOINTS,
  GSWHEEL_LEG_ACTUATOR_IDS,
  GSWHEEL_LEG_JOINT_NAMES,
  GSWHEEL_LEG_POS_ACTION_SCALE,
  GSWHEEL_NONWHEEL_JOINT_NAMES,
  GSWHEEL_WHEEL_JOINT_RE,
  get_gswheel_robot_cfg,
)
from mjlab.asset_zoo.robots.gswheel.gswheel_constants import (
  GSWHEEL_PRIMARY_FEET_DISTANCE_MAX_M,
  GSWHEEL_PRIMARY_FEET_DISTANCE_MIN_M,
  GSWHEEL_STANCE_SHAPE_JOINT_NAMES,
  GSWHEEL_WHEEL_JOINT_VEL_ACTION_SCALE,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg, JointVelocityActionCfg
from mjlab.envs.mdp.metrics import mean_action_acc
from mjlab.envs.mdp.rewards import (
  action_rate_l2,
  flat_orientation_l2,
  joint_acc_l2,
  joint_pos_limits,
  joint_torques_l2,
  joint_vel_l2,
)
from mjlab.envs.mdp.terminations import time_out
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp as vel_mdp
from mjlab.tasks.velocity.config.tron_wf import isaac_wf_mdp as iw
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.mdp.terminations import illegal_contact
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

# Isaac WF ``limx_base_env_cfg.py`` uses Gaussian noise on policy terms; mjlab maps
# each to ``UniformNoiseCfg`` with ±3σ (same convention as ``tron_wf/env_cfgs.py``).
_G3 = 3.0
_NOISE_ANG = Unoise(n_min=-0.05 * _G3, n_max=0.05 * _G3)  # std 0.05
_NOISE_GRAV = Unoise(n_min=-0.025 * _G3, n_max=0.025 * _G3)  # std 0.025
_NOISE_JP = Unoise(n_min=-0.01 * _G3, n_max=0.01 * _G3)
_NOISE_JV = Unoise(n_min=-0.01 * _G3, n_max=0.01 * _G3)
_NOISE_ACT = Unoise(n_min=-0.01 * _G3, n_max=0.01 * _G3)

# Isaac-style undesired bodies (anything colliding with terrain except wheels).
_GSWHEEL_UNDESIRED_BODY_RE = (
  r"(body|head|waist1|waist2|left_arm_[1-5]|right_arm_[1-5]|left_leg_[1-5]|right_leg_[1-5])"
)
_GSWHEEL_LINK_MASS_BODY_RE = _GSWHEEL_UNDESIRED_BODY_RE
_GSWHEEL_ALL_WHEEL_BODIES_RE = r"(left_wheel_1|right_wheel_1|left_wheel_2|right_wheel_2)"


def _robot_asset_cfg() -> SceneEntityCfg:
  return SceneEntityCfg("robot")


def _leg_joint_cfg() -> SceneEntityCfg:
  return SceneEntityCfg("robot", joint_names=GSWHEEL_LEG_JOINT_NAMES, preserve_order=True)


def _leg_stance_shape_joint_cfg() -> SceneEntityCfg:
  """Leg_4/5 + aux ``wheel_2`` — defaults follow ``leg_stance``."""
  return SceneEntityCfg(
    "robot",
    joint_names=GSWHEEL_STANCE_SHAPE_JOINT_NAMES,
    preserve_order=True,
  )


def _all_joint_cfg() -> SceneEntityCfg:
  return SceneEntityCfg("robot", joint_names=(".*",))


def _all_act_cfg() -> SceneEntityCfg:
  return SceneEntityCfg("robot", actuator_names=(".*",))


def _primary_wheel_body_cfg() -> SceneEntityCfg:
  """Left / right primary wheel links (two feet) for symmetry and spacing rewards."""
  return SceneEntityCfg("robot", body_names=("left_wheel_1", "right_wheel_1"), preserve_order=True)


def _aux_wheel_body_cfg() -> SceneEntityCfg:
  """Left / right auxiliary wheel links (two feet).

  Used for terms that need exactly two bodies (left/right). Since auxiliary and
  primary wheels are different bodies, we apply the same shaping to each pair
  with separate reward terms.
  """
  return SceneEntityCfg(
    "robot",
    body_names=("left_wheel_2", "right_wheel_2"),
    preserve_order=True,
  )


def _nonwheel_joint_cfg() -> SceneEntityCfg:
  return SceneEntityCfg("robot", joint_names=GSWHEEL_NONWHEEL_JOINT_NAMES)


def _drive_wheel_joint_cfg() -> SceneEntityCfg:
  """Velocity-actuated drive hinges only (``joint_*_wheel_1``); ``wheel_2`` is passive."""
  return SceneEntityCfg("robot", joint_names=GSWHEEL_DRIVE_WHEEL_JOINTS, preserve_order=True)


def _aux_omni_wheel_geom_cfg() -> SceneEntityCfg:
  """Auxiliary ``wheel_2`` collision geoms (casters / omni wheels in hardware)."""
  return SceneEntityCfg(
    "robot",
    geom_names=("left_wheel_2_collision", "right_wheel_2_collision"),
    preserve_order=True,
  )


def _leg_pd_actuator_cfg() -> SceneEntityCfg:
  """Leg BuiltinPosition groups (indices follow ``GSWHEEL_LEG_ACTUATOR_IDS``)."""
  return SceneEntityCfg("robot", actuator_ids=list(GSWHEEL_LEG_ACTUATOR_IDS))


def _gswheel_contact_sensors() -> tuple[ContactSensorCfg, ...]:
  undesired = ContactSensorCfg(
    name="undesired_terrain_contact",
    primary=ContactMatch(
      mode="body",
      pattern=_GSWHEEL_UNDESIRED_BODY_RE,
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=0,
  )
  base_term = ContactSensorCfg(
    name="base_terrain_contact",
    primary=ContactMatch(mode="body", pattern="body", entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("force",),
    reduce="maxforce",
    num_slots=1,
    history_length=4,
  )
  wheel_forces = ContactSensorCfg(
    name="wheel_terrain_contact",
    primary=ContactMatch(
      mode="body",
      pattern=_GSWHEEL_ALL_WHEEL_BODIES_RE,
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("force",),
    reduce="netforce",
    num_slots=1,
  )
  return (undesired, base_term, wheel_forces)


def _gswheel_flat_base_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Flat velocity MDP for bundled ``gs_mjlab.xml`` (no Tron asset).

  **Reference alignment (Isaac WF)**: reward kernels/weights, many shaping helpers, and
  command/event *ideas* are taken from
  ``tron1-rl-isaaclab/.../cfg/WF/limx_base_env_cfg.py`` / wheelfoot env cfgs, modulo
  GSWheel bodies and wheel-mode actions.

  **Actor temporal stack**: observations are split into ``actor_state`` (current frame)
  and ``actor_hist`` (10× flattened), matching the Isaac WF layout. The policy uses
  :class:`~mjlab.rl.models.HistoryEncoderMlpActor` (history MLP → 3-D + concat state)
  as in ``limx_rsl_rl_ppo_cfg.py`` / custom Isaac PPO (see ``gswheel/rl_cfg.py``).
  """
  cfg = make_velocity_env_cfg()

  # Max episode duration before ``time_out`` (was 20 s; logs show ``mean_episode_length`` saturating
  # at 1000 steps = 20/0.02, so policies hit horizon every rollout). Longer horizon = more continuous
  # locomotion signal per episode (40 s → 2000 env steps at default step_dt).
  cfg.episode_length_s = 20.0

  cfg.scene.entities = {"robot": get_gswheel_robot_cfg()}

  cfg.sim.njmax = 400
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = None
  # Base ``make_velocity_env_cfg`` uses 5 ms steps and only 10 solver iterations,
  # which under-resolves contacts for a heavy wheeled humanoid (visible sinking /
  # apparent ground penetration). Finer substeps + stronger Newton/line-search,
  # while keeping env step_dt = 0.02 s (0.002 × 10 == 0.005 × 4).
  cfg.sim.mujoco.timestep = 0.002
  cfg.decimation = 10
  cfg.sim.mujoco.iterations = 64
  cfg.sim.mujoco.ls_iterations = 50
  cfg.sim.mujoco.impratio = 5.0
  cfg.sim.mujoco.cone = "elliptic"

  assert cfg.scene.terrain is not None
  cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="plane",
    terrain_generator=None,
    max_init_terrain_level=0,
  )

  cfg.scene.sensors = tuple(_gswheel_contact_sensors())

  cfg.seed = 42

  # Actor stack matches Isaac ``WF/limx_base_env_cfg.py`` ``PolicyCfg`` + ``HistoryObsCfg``:
  # no ``base_lin_vel`` on policy (only critic); ``velocity_commands`` like
  # ``CommandsObsCfg`` (no noise there in Isaac).
  actor_terms = {
    "velocity_commands": ObservationTermCfg(
      func=envs_mdp.generated_commands,
      params={"command_name": "twist"},
      clip=(-100.0, 100.0),
      scale=1.0,
    ),
    "leg_stance_command": ObservationTermCfg(
      func=envs_mdp.generated_commands,
      params={"command_name": "leg_stance"},
      clip=(-100.0, 100.0),
      scale=1.0,
    ),
    "base_ang_vel": ObservationTermCfg(
      func=envs_mdp.base_ang_vel,
      noise=_NOISE_ANG,
      clip=(-100.0, 100.0),
      scale=0.25,
    ),
    "projected_gravity": ObservationTermCfg(
      func=envs_mdp.projected_gravity,
      noise=_NOISE_GRAV,
      clip=(-100.0, 100.0),
      scale=1.0,
    ),
    "joint_pos": ObservationTermCfg(
      func=iw.joint_pos_rel_exclude_wheel,
      params={"asset_cfg": _leg_joint_cfg(), "wheel_joint_names": GSWHEEL_WHEEL_JOINT_RE},
      noise=_NOISE_JP,
    ),
    "joint_vel": ObservationTermCfg(
      func=envs_mdp.joint_vel_rel,
      params={"asset_cfg": _all_joint_cfg()},
      noise=_NOISE_JV,
      clip=(-100.0, 100.0),
      scale=0.05,
    ),
    "last_action": ObservationTermCfg(
      func=envs_mdp.last_action,
      noise=_NOISE_ACT,
      clip=(-100.0, 100.0),
      scale=1.0,
    ),
  }

  critic_terms = {
    "base_lin_vel": ObservationTermCfg(
      func=envs_mdp.base_lin_vel,
      clip=(-100.0, 100.0),
      scale=1.0,
    ),
    "base_ang_vel": ObservationTermCfg(
      func=envs_mdp.base_ang_vel,
      clip=(-100.0, 100.0),
      scale=1.0,
    ),
    "projected_gravity": ObservationTermCfg(
      func=envs_mdp.projected_gravity,
      clip=(-100.0, 100.0),
      scale=1.0,
    ),
    "joint_pos": ObservationTermCfg(
      func=envs_mdp.joint_pos_rel,
      params={"asset_cfg": _all_joint_cfg()},
      clip=(-100.0, 100.0),
      scale=1.0,
    ),
    "joint_vel": ObservationTermCfg(
      func=iw.joint_vel_absolute,
      params={"asset_cfg": _all_joint_cfg()},
      clip=(-100.0, 100.0),
      scale=1.0,
    ),
    "last_action": ObservationTermCfg(
      func=envs_mdp.last_action,
      clip=(-100.0, 100.0),
      scale=1.0,
    ),
    "robot_joint_torque": ObservationTermCfg(
      func=iw.isaac_qfrc_flat,
      params={"asset_cfg": _robot_asset_cfg()},
    ),
    "robot_joint_acc": ObservationTermCfg(
      func=iw.isaac_joint_acc_flat,
      params={"asset_cfg": _robot_asset_cfg()},
    ),
    "feet_lin_vel": ObservationTermCfg(
      func=iw.isaac_feet_lin_vel_w,
      params={"asset_cfg": _primary_wheel_body_cfg()},
    ),
    "robot_mass": ObservationTermCfg(
      func=iw.isaac_body_mass_flat,
      params={"asset_cfg": _robot_asset_cfg()},
    ),
    "robot_inertia": ObservationTermCfg(
      func=iw.isaac_body_inertia_flat,
      params={"asset_cfg": _robot_asset_cfg()},
    ),
    "robot_joint_pos": ObservationTermCfg(
      func=iw.isaac_default_joint_pos,
      params={"asset_cfg": _robot_asset_cfg()},
    ),
    "robot_joint_stiffness": ObservationTermCfg(
      func=iw.isaac_actuator_kp_flat,
      params={"asset_cfg": _robot_asset_cfg()},
    ),
    "robot_joint_damping": ObservationTermCfg(
      func=iw.isaac_actuator_kd_flat,
      params={"asset_cfg": _robot_asset_cfg()},
    ),
    "robot_pos": ObservationTermCfg(
      func=iw.isaac_root_pos_w,
      params={"asset_cfg": _robot_asset_cfg()},
    ),
    "robot_vel": ObservationTermCfg(
      func=iw.isaac_root_vel_w,
      params={"asset_cfg": _robot_asset_cfg()},
    ),
    "robot_material_properties": ObservationTermCfg(
      func=iw.isaac_geom_friction_flat,
      params={"asset_cfg": _robot_asset_cfg()},
    ),
    "feet_contact_force": ObservationTermCfg(
      func=iw.isaac_wheel_contact_force_flat,
      params={"sensor_name": "wheel_terrain_contact"},
    ),
  }

  cfg.observations = {
    "actor_state": ObservationGroupCfg(
      terms=actor_terms,
      concatenate_terms=True,
      enable_corruption=True,
      history_length=1,
      flatten_history_dim=True,
    ),
    "actor_hist": ObservationGroupCfg(
      terms=actor_terms,
      concatenate_terms=True,
      enable_corruption=True,
      history_length=10,
      flatten_history_dim=True,
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms,
      concatenate_terms=True,
      enable_corruption=False,
    ),
  }

  cfg.actions = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=GSWHEEL_LEG_JOINT_NAMES,
      scale=GSWHEEL_LEG_POS_ACTION_SCALE,
      use_default_offset=True,
      preserve_order=True,
    ),
    "joint_vel": JointVelocityActionCfg(
      entity_name="robot",
      actuator_names=GSWHEEL_DRIVE_WHEEL_JOINTS,
      scale=GSWHEEL_WHEEL_JOINT_VEL_ACTION_SCALE,
      use_default_offset=True,
      preserve_order=True,
    ),
  }

  cfg.commands = {
    "twist": UniformVelocityCommandCfg(
      entity_name="robot",
      # Longer nominal hold + ``hold_until_tracked``: do not draw a new twist until within tol
      # (or ``track_hold_max_extra_s``), so the policy can finish the current velocity/heading.
      resampling_time_range=(6.0, 12.0),
      hold_until_tracked=False,
      track_lin_vel_tol_mps=0.12,
      track_ang_vel_tol_rps=0.16,
      resample_hold_extend_s=0.65,
      track_hold_max_extra_s=30.0,
      rel_standing_envs=0.02,
      rel_heading_envs=1.0,
      rel_world_envs=0.0,
      rel_forward_envs=0.0,
      heading_command=True,
      heading_control_stiffness=0.7,
      debug_vis=True,
      ranges=UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(-0.5, 0.5),
        lin_vel_y=(0.0, 0.0),
        ang_vel_z=(-0.5, 0.5),
        heading=(-math.pi, math.pi),
      ),
    ),
    "leg_stance": vel_mdp.GswheelLegStanceCommandCfg(
      resampling_time_range=(4.0, 10.0),
      rel_spread_envs=0.5,
    ),
  }

  cfg.viewer.body_name = "body"

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.viz.z_offset = 1.0

  _alpha_lo = 0.5 * math.log(0.8)
  _alpha_hi = 0.5 * math.log(1.2)

  cfg.events = {
    "gswheel_prepare_foot_radius": EventTermCfg(
      func=iw.isaac_startup_prepare_tron,
      mode="startup",
      params={"foot_radius": 0.107},
    ),
    "add_base_mass": EventTermCfg(
      func=dr.body_mass,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names="body"),
        "ranges": (-1.0, 2.0),
        "operation": "add",
        "distribution": "uniform",
      },
    ),
    "add_link_mass": EventTermCfg(
      func=dr.pseudo_inertia,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=_GSWHEEL_LINK_MASS_BODY_RE),
        "alpha_range": (_alpha_lo, _alpha_hi),
        "distribution": "uniform",
      },
    ),
    "randomize_mass_inertia": EventTermCfg(
      func=dr.pseudo_inertia,
      mode="startup",
      params={
        "asset_cfg": _robot_asset_cfg(),
        "alpha_range": (_alpha_lo, _alpha_hi),
        "distribution": "uniform",
      },
    ),
    "robot_physics_material": EventTermCfg(
      func=dr.geom_friction,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=(".*",)),
        "ranges": (0.4, 1.2),
        "operation": "abs",
        "distribution": "uniform",
      },
    ),
    # After global friction DR: force low tangential friction on aux wheel_2 (omni casters).
    "gswheel_omni_wheel_friction": EventTermCfg(
      func=dr.geom_friction,
      mode="startup",
      params={
        "asset_cfg": _aux_omni_wheel_geom_cfg(),
        "operation": "abs",
        "ranges": (0.16, 0.28),
        "distribution": "uniform",
      },
    ),
    "robot_joint_stiffness_and_damping_startup": EventTermCfg(
      func=dr.pd_gains,
      mode="startup",
      params={
        "asset_cfg": _leg_pd_actuator_cfg(),
        "kp_range": (0.92, 1.08),
        "kd_range": (0.92, 1.08),
        "operation": "scale",
        "distribution": "uniform",
      },
    ),
    "robot_center_of_mass": EventTermCfg(
      func=dr.body_com_offset,
      mode="startup",
      params={
        "asset_cfg": _robot_asset_cfg(),
        "ranges": {
          0: (-0.075, 0.075),
          1: (-0.075, 0.075),
          2: (-0.075, 0.075),
        },
        "operation": "add",
        "distribution": "uniform",
      },
    ),
    "reset_scene_to_default": EventTermCfg(
      func=envs_mdp.reset_scene_to_default,
      mode="reset",
    ),
    # No ``reset_root_state_uniform`` / ``reset_joints_by_offset``: root and non-leg joints
    # stay nominal from ``gswheel_constants`` (``GSWHEEL_DEFAULT_JOINT_POS``).
    "randomize_actuator_gains": EventTermCfg(
      func=dr.pd_gains,
      mode="reset",
      params={
        "asset_cfg": _leg_pd_actuator_cfg(),
        "kp_range": (0.9, 1.1),
        "kd_range": (0.9, 1.1),
        "operation": "scale",
        "distribution": "uniform",
      },
    ),
  }

  # Full Isaac WF-style reward stack; ``pen_joint_vel_wheel_l2`` uses drive wheels only.
  cfg.rewards = {
    "keep_balance": RewardTermCfg(func=iw.stay_alive, weight=1.0),
    "stand_still": RewardTermCfg(
      func=iw.stand_still,
      weight=-2.0,
    ),
    "rew_lin_vel_xy": RewardTermCfg(
      func=vel_mdp.track_lin_vel_xy_exp,
      weight=3.0,
      params={
        "command_name": "twist",
        "std": math.sqrt(0.2),
      },
    ),
    "rew_ang_vel_z": RewardTermCfg(
      func=vel_mdp.track_ang_vel_z_exp,
      # Favor smoother yaw behavior over aggressive high-frequency correction.
      weight=1.2,
      params={
        "command_name": "twist",
        "std": math.sqrt(0.2),
      },
    ),
    "rew_leg_stance": RewardTermCfg(
      func=vel_mdp.track_leg_stance_joints_exp,
      weight=1.5,
      params={
        "std": math.sqrt(0.25),
        "asset_cfg": _leg_stance_shape_joint_cfg(),
      },
    ),
    "rew_leg_symmetry": RewardTermCfg(
      func=iw.leg_symmetry,
      weight=0.5,
      params={
        "std": math.sqrt(0.5),
        "asset_cfg": _primary_wheel_body_cfg(),
      },
    ),
    "rew_same_foot_x_position": RewardTermCfg(
      func=iw.same_feet_x_position,
      weight=-20.0,
      params={"asset_cfg": _primary_wheel_body_cfg()},
    ),
    "pen_lin_vel_z": RewardTermCfg(func=iw.lin_vel_z_l2, weight=-0.3),
    "pen_ang_vel_xy": RewardTermCfg(func=iw.ang_vel_xy_l2, weight=-0.3),
    "pen_joint_torque": RewardTermCfg(
      func=joint_torques_l2,
      weight=-0.00004,
    ),
    "pen_joint_accel": RewardTermCfg(
      func=joint_acc_l2,
      weight=-1.5e-7,
    ),
    # The stable policy still shows visibly jerky inference. Increase first- and
    # second-order action smoothness costs so the controller stops using rapid
    # step-to-step corrections, especially during turning.
    "pen_action_rate": RewardTermCfg(func=action_rate_l2, weight=-0.08),
    "pen_non_wheel_pos_limits": RewardTermCfg(
      func=joint_pos_limits,
      weight=-0.5,
      params={"asset_cfg": _nonwheel_joint_cfg()},
    ),
    "undesired_contacts": RewardTermCfg(
      func=iw.undesired_contacts,
      weight=-0.25,
      params={"sensor_name": "undesired_terrain_contact", "threshold": 10.0},
    ),
    "pen_action_smoothness": RewardTermCfg(
      func=iw.ActionSmoothnessPenaltyIsaac,
      weight=-0.03,
    ),
    "pen_flat_orientation_l2": RewardTermCfg(
      func=flat_orientation_l2,
      # Stronger than Isaac WF default: velocity tracking otherwise favors a crouch / lean.
      weight=-18.0,
    ),
    "pen_root_pitch_w": RewardTermCfg(
      func=iw.root_pitch_l2_w,
      weight=-14.0,
    ),
    "pen_primary_wheel_xy_clearance": RewardTermCfg(
      func=iw.feet_distance_isaac,
      weight=-30.0,
      params={
        "min_feet_distance": GSWHEEL_PRIMARY_FEET_DISTANCE_MIN_M,
        "max_feet_distance": GSWHEEL_PRIMARY_FEET_DISTANCE_MAX_M,
        "asset_cfg": _primary_wheel_body_cfg(),
      },
    ),
    # Keep the same target for now and reduce its dominance; the logs show this
    # term overwhelms total return long before the locomotion metrics saturate.
    "pen_base_height": RewardTermCfg(
      func=iw.base_com_height_isaac,
      weight=-10.0,
      params={"target_height": 1.29},
    ),
    "pen_joint_power_l1": RewardTermCfg(
      func=iw.joint_powers_l1,
      weight=-2e-5,
    ),
    "pen_joint_vel_wheel_l2": RewardTermCfg(
      func=joint_vel_l2,
      weight=-2e-3,
      params={"asset_cfg": _drive_wheel_joint_cfg()},
    ),
    "pen_vel_non_wheel_l2": RewardTermCfg(
      func=joint_vel_l2,
      weight=-0.03,
      params={"asset_cfg": _nonwheel_joint_cfg()},
    ),
  }

  cfg.terminations = {
    "time_out": TerminationTermCfg(func=time_out, time_out=True),
    "base_contact": TerminationTermCfg(
      func=illegal_contact,
      params={"sensor_name": "base_terrain_contact", "force_threshold": 24.0},
    ),
  }

  cfg.curriculum = {}
  cfg.metrics = {
    "mean_action_acc": MetricsTermCfg(func=mean_action_acc),
    "mean_abs_action_delta": MetricsTermCfg(func=vel_mdp.mean_abs_action_delta),
    "imu_accel_x": MetricsTermCfg(
      func=vel_mdp.builtin_sensor_axis,
      params={"sensor_name": "robot/accel_sensor", "axis": 0},
    ),
    "imu_accel_y": MetricsTermCfg(
      func=vel_mdp.builtin_sensor_axis,
      params={"sensor_name": "robot/accel_sensor", "axis": 1},
    ),
    "imu_accel_z": MetricsTermCfg(
      func=vel_mdp.builtin_sensor_axis,
      params={"sensor_name": "robot/accel_sensor", "axis": 2},
    ),
    "imu_accel_norm": MetricsTermCfg(
      func=vel_mdp.builtin_sensor_norm,
      params={"sensor_name": "robot/accel_sensor"},
    ),
    "track_lin_vel_xy_mse": MetricsTermCfg(
      func=vel_mdp.track_lin_vel_xy_mse,
      params={"command_name": "twist", "asset_cfg": _robot_asset_cfg()},
    ),
    "track_leg_stance_joints_mse": MetricsTermCfg(
      func=vel_mdp.track_leg_stance_joints_mse,
      params={"asset_cfg": _leg_stance_shape_joint_cfg()},
    ),
    "track_ang_vel_z_mse": MetricsTermCfg(
      func=vel_mdp.track_ang_vel_z_mse,
      params={"command_name": "twist", "asset_cfg": _robot_asset_cfg()},
    ),
    "base_orientation_shake_ms": MetricsTermCfg(
      func=vel_mdp.base_orientation_shake_ms,
      params={"asset_cfg": _robot_asset_cfg()},
    ),
    "planar_speed_xy": MetricsTermCfg(
      func=vel_mdp.planar_speed_xy_w,
      params={"asset_cfg": _robot_asset_cfg()},
    ),
    "root_height_w": MetricsTermCfg(
      func=vel_mdp.root_height_w,
      params={"asset_cfg": _robot_asset_cfg()},
    ),
    "mechanical_power": MetricsTermCfg(
      func=vel_mdp.mechanical_power_w,
      params={"asset_cfg": _robot_asset_cfg()},
    ),
    "mechanical_power_per_planar_speed": MetricsTermCfg(
      func=vel_mdp.mechanical_power_per_planar_speed,
      params={"asset_cfg": _robot_asset_cfg(), "speed_floor": 0.12},
    ),
    "d_primary": MetricsTermCfg(
      func=vel_mdp.wheel_pair_xy_distance_m,
      params={"asset_cfg": _primary_wheel_body_cfg()},
    ),
    "d_aux": MetricsTermCfg(
      func=vel_mdp.wheel_pair_xy_distance_m,
      params={"asset_cfg": _aux_wheel_body_cfg()},
    ),
  }

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor_state"].enable_corruption = False
    cfg.observations["actor_hist"].enable_corruption = False
    cfg.events.pop("randomize_actuator_gains", None)
    cfg.events.pop("add_base_mass", None)
    cfg.events.pop("add_link_mass", None)
    cfg.events.pop("robot_physics_material", None)
    cfg.events.pop("gswheel_omni_wheel_friction", None)
    cfg.events.pop("robot_joint_stiffness_and_damping_startup", None)
    cfg.events.pop("randomize_mass_inertia", None)
    cfg.events.pop("robot_center_of_mass", None)
    # Keep ``reset_scene_to_default``: without it, play never applies
    # ``entity.data.default_joint_pos`` (including ``leg_stance``) to the sim, so the
    # robot stays visually stuck in the MJCF keyframe (four-wheel spread) while the
    # policy observes a different commanded stance.
    cfg.events.pop("reset_root_state_uniform", None)
    cfg.events.pop("reset_joints_by_offset", None)

    # cfg.events.pop("push_robot_base", None)
    _tc = cfg.commands["twist"]
    assert isinstance(_tc, UniformVelocityCommandCfg)
    cfg.commands["twist"] = replace(
      _tc,
      hold_until_tracked=False,
      resampling_time_range=(6.0, 18.0),
    )
    _ls = cfg.commands.get("leg_stance")
    if isinstance(_ls, vel_mdp.GswheelLegStanceCommandCfg):
      # Shorter than train so stance switches are easier to see when stepping live.
      cfg.commands["leg_stance"] = replace(
        _ls,
        resampling_time_range=(4.0, 8.0),
      )

  return cfg


def gswheel_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Flat velocity; policy drives **drive wheels only** (``wheel_2`` passive in MJCF)."""
  return _gswheel_flat_base_cfg(play=play)


def gswheel_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Blind rough terrain (no height scan), following Isaac ``WFBlindRough`` *layout*.

  Terrain generator + curriculum mirror ``BLIND_ROUGH_TERRAINS_*`` and Isaac rough
  wiring where applicable; same ``actor_state`` / ``actor_hist`` + history encoder
  policy as the flat task.
  """
  cfg = gswheel_flat_env_cfg(play=play)
  from mjlab.terrains.config import (
    BLIND_ROUGH_TERRAINS_CFG,
    BLIND_ROUGH_TERRAINS_PLAY_CFG,
  )

  assert cfg.scene.terrain is not None
  rough_terrain_cfg = replace(BLIND_ROUGH_TERRAINS_PLAY_CFG) if play else replace(
    BLIND_ROUGH_TERRAINS_CFG,
    num_rows=6,
    num_cols=8,
    curriculum=False,
    difficulty_range=(0.0, 0.35),
  )
  cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=rough_terrain_cfg,
    max_init_terrain_level=0,
  )
  cfg.sim.nconmax = 70
  cfg.sim.mujoco.ccd_iterations = 500
  cfg.sim.contact_sensor_maxmatch = 500
  cfg.terminations["out_of_terrain_bounds"] = TerminationTermCfg(
    func=vel_mdp.out_of_terrain_bounds,
    time_out=True,
  )

  if not play:
    # Keep rough-terrain training feasible on modest hardware by disabling
    # terrain difficulty progression and pinning to low initial levels.
    cfg.curriculum.pop("terrain_levels", None)

  if play:
    cfg.terminations.pop("out_of_terrain_bounds", None)

  return cfg
