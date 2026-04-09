"""Tron / LimX wheelfoot velocity — Isaac Lab ``WFEnvCfg`` / ``WFBlindFlat`` alignment.

Mirrors ``bipedal_locomotion/.../cfg/WF/limx_base_env_cfg.py`` and
``robots/limx_wheelfoot_env_cfg.py`` (flat plane, no height scan, no terrain curriculum).
"""

from __future__ import annotations

import math
from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.rewards import (
  action_rate_l2,
  flat_orientation_l2,
  is_terminated,
  joint_acc_l2,
  joint_pos_limits,
  joint_torques_l2,
  joint_vel_l2,
)
from mjlab.envs.mdp.terminations import time_out
from mjlab.envs.mdp.actions import JointPositionActionCfg, JointVelocityActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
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

from mjlab.asset_zoo.robots.tron_wheelfoot.wf_tron_constants import (
  LEG_JOINT_NAMES,
  TRON_LEG_POS_ACTION_SCALE,
  get_tron_wf_robot_cfg,
)

# Isaac Gaussian std → uniform ±3σ for ``UniformNoiseCfg``.
_G3 = 3.0
_NOISE_ANG = Unoise(n_min=-0.05 * _G3, n_max=0.05 * _G3)
_NOISE_GRAV = Unoise(n_min=-0.025 * _G3, n_max=0.025 * _G3)
_NOISE_JP = Unoise(n_min=-0.01 * _G3, n_max=0.01 * _G3)
_NOISE_JV = Unoise(n_min=-0.01 * _G3, n_max=0.01 * _G3)
_NOISE_ACT = Unoise(n_min=-0.01 * _G3, n_max=0.01 * _G3)


def _robot_asset_cfg() -> SceneEntityCfg:
  return SceneEntityCfg("robot")


def _leg_joint_cfg() -> SceneEntityCfg:
  return SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES, preserve_order=True)


def _all_joint_cfg() -> SceneEntityCfg:
  return SceneEntityCfg("robot", joint_names=(".*",))


def _all_act_cfg() -> SceneEntityCfg:
  return SceneEntityCfg("robot", actuator_names=(".*",))


def _wheel_body_cfg() -> SceneEntityCfg:
  return SceneEntityCfg("robot", body_names=r"wheel_[LR]_Link")


def _nonwheel_joint_cfg() -> SceneEntityCfg:
  return SceneEntityCfg("robot", joint_names=r"(?!wheel_).*")


def _wheel_joint_cfg() -> SceneEntityCfg:
  return SceneEntityCfg("robot", joint_names=r"wheel_[LR]_Joint")


def _leg_pd_actuator_cfg() -> SceneEntityCfg:
  """``pd_gains`` indexes ``Entity.actuators`` (Python list): ``[0]`` legs, ``[1]`` wheels."""
  return SceneEntityCfg("robot", actuator_ids=[0])


def _isaac_contact_sensors() -> tuple[ContactSensorCfg, ...]:
  """Contact sensors analogous to Isaac ``contact_forces`` (split by body group)."""
  undesired = ContactSensorCfg(
    name="undesired_terrain_contact",
    primary=ContactMatch(
      mode="body",
      pattern=r"(abad_[LR]_Link|hip_[LR]_Link|knee_[LR]_Link|base_Link)",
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
    primary=ContactMatch(mode="body", pattern="base_Link", entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("force",),
    reduce="maxforce",
    num_slots=1,
    history_length=4,
  )
  wheel_forces = ContactSensorCfg(
    name="wheel_terrain_contact",
    primary=ContactMatch(mode="body", pattern=r"wheel_[LR]_Link", entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("force",),
    reduce="netforce",
    num_slots=1,
  )
  return (undesired, base_term, wheel_forces)


def tron_wf_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Flat-ground velocity tracking for Tron wheelfoot (Isaac ``WFBlindFlatEnvCfg`` MDP)."""
  cfg = make_velocity_env_cfg()

  cfg.scene.entities = {"robot": get_tron_wf_robot_cfg()}

  cfg.sim.njmax = 300
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = None

  assert cfg.scene.terrain is not None
  cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="plane",
    terrain_generator=None,
    max_init_terrain_level=0,
  )

  cfg.scene.sensors = tuple(_isaac_contact_sensors())

  cfg.seed = 42

  # --- Actor observations ---
  # Standard Isaac ``PolicyCfg`` is 28-D; many RSL runs concatenate ``CommandsObsCfg`` (3)
  # + base linear velocity (3) with the policy stack → **34-D** (matches common checkpoints).
  # Order: command, base_lin_vel, then proprioception (must match checkpoint training order).
  _NOISE_LIN = Unoise(n_min=-0.5, n_max=0.5)
  _NOISE_CMD = Unoise(n_min=-0.01, n_max=0.01)
  actor_terms = {
    "velocity_commands": ObservationTermCfg(
      func=envs_mdp.generated_commands,
      params={"command_name": "twist"},
      noise=_NOISE_CMD,
      clip=(-100.0, 100.0),
      scale=1.0,
    ),
    "base_lin_vel": ObservationTermCfg(
      func=envs_mdp.base_lin_vel,
      noise=_NOISE_LIN,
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
      params={"asset_cfg": _leg_joint_cfg(), "wheel_joint_names": r"wheel_[RL]_Joint"},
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
      params={"asset_cfg": _wheel_body_cfg()},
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
    "actor": ObservationGroupCfg(
      terms=actor_terms,
      concatenate_terms=True,
      enable_corruption=True,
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
      actuator_names=LEG_JOINT_NAMES,
      scale=TRON_LEG_POS_ACTION_SCALE,
      use_default_offset=True,
      preserve_order=True,
    ),
    "joint_vel": JointVelocityActionCfg(
      entity_name="robot",
      actuator_names=("wheel_L_Joint", "wheel_R_Joint"),
      scale=1.0,
      use_default_offset=True,
      preserve_order=True,
    ),
  }

  cfg.commands = {
    "twist": UniformVelocityCommandCfg(
      entity_name="robot",
      resampling_time_range=(3.0, 15.0),
      rel_standing_envs=0.02,
      rel_heading_envs=1.0,
      rel_world_envs=0.0,
      rel_forward_envs=0.0,
      heading_command=True,
      heading_control_stiffness=1.0,
      debug_vis=True,
      ranges=UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(-0.7, 0.7),
        lin_vel_y=(-0.5, 0.5),
        ang_vel_z=(-math.pi, math.pi),
        heading=(-math.pi, math.pi),
      ),
    )
  }

  cfg.viewer.body_name = "base_Link"

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.viz.z_offset = 0.85

  _alpha_lo = 0.5 * math.log(0.8)
  _alpha_hi = 0.5 * math.log(1.2)

  cfg.events = {
    "isaac_prepare_tron": EventTermCfg(
      func=iw.isaac_startup_prepare_tron,
      mode="startup",
      params={"foot_radius": 0.127},
    ),
    "add_base_mass": EventTermCfg(
      func=dr.body_mass,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names="base_Link"),
        "ranges": (-5.0, 5.0),
        "operation": "add",
        "distribution": "uniform",
      },
    ),
    "add_link_mass": EventTermCfg(
      func=dr.pseudo_inertia,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=r".*_[LR]_Link"),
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
    "robot_joint_stiffness_and_damping_startup": EventTermCfg(
      func=dr.pd_gains,
      mode="startup",
      params={
        "asset_cfg": _leg_pd_actuator_cfg(),
        "kp_range": (60.0, 80.0),
        "kd_range": (3.5, 5.0),
        "operation": "abs",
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
    "reset_robot_base": EventTermCfg(
      func=envs_mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {
          "x": (-0.5, 0.5),
          "y": (-0.5, 0.5),
          "yaw": (-3.14, 3.14),
        },
        "velocity_range": {
          "x": (-0.5, 0.5),
          "y": (-0.5, 0.5),
          "z": (-0.5, 0.5),
          "roll": (-0.5, 0.5),
          "pitch": (-0.5, 0.5),
          "yaw": (-0.5, 0.5),
        },
        "asset_cfg": _robot_asset_cfg(),
      },
    ),
    "reset_robot_joints": EventTermCfg(
      func=envs_mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-0.2, 0.2),
        "velocity_range": (-0.5, 0.5),
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      },
    ),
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
    # mjlab velocity-task style: perturb root velocity (not Isaac external wrench).
    "push_robot": EventTermCfg(
      func=envs_mdp.push_by_setting_velocity,
      mode="interval",
      interval_range_s=(1.0, 3.0),
      params={
        "velocity_range": {
          "x": (-1.2, 1.2),
          "y": (-1.2, 1.2),
          "z": (-0.6, 0.6),
          "roll": (-1.0, 1.0),
          "pitch": (-1.0, 1.0),
          "yaw": (-1.2, 1.2),
        },
      },
    ),
  }

  cfg.rewards = {
    "keep_balance": RewardTermCfg(func=iw.stay_alive, weight=4.0),
    "termination_penalty": RewardTermCfg(func=is_terminated, weight=-2500.0),
    "stand_still": RewardTermCfg(
      func=iw.stand_still,
      weight=-5.0,
      params={"command_name": "twist"},
    ),
    "rew_lin_vel_xy": RewardTermCfg(
      func=vel_mdp.track_linear_velocity_stable,
      weight=3.0,
      params={
        "command_name": "twist",
        "std": math.sqrt(0.2),
        "asset_cfg": _robot_asset_cfg(),
        "max_projected_gravity_xy_sq": 0.12,
      },
    ),
    "rew_ang_vel_z": RewardTermCfg(
      func=vel_mdp.track_angular_velocity_stable,
      weight=1.0,
      params={
        "command_name": "twist",
        "std": math.sqrt(0.25),
        "asset_cfg": _robot_asset_cfg(),
        "max_projected_gravity_xy_sq": 0.12,
      },
    ),
    "rew_leg_symmetry": RewardTermCfg(
      func=iw.leg_symmetry,
      weight=0.75,
      params={
        "std": math.sqrt(0.5),
        "asset_cfg": _wheel_body_cfg(),
      },
    ),
    "rew_same_foot_x_position": RewardTermCfg(
      func=iw.same_feet_x_position,
      weight=-50.0,
      params={"asset_cfg": _wheel_body_cfg()},
    ),
    "pen_feet_lateral_balance": RewardTermCfg(
      func=iw.feet_lateral_sum_l2,
      weight=-12.0,
      params={"asset_cfg": _wheel_body_cfg()},
    ),
    "pen_lin_vel_z": RewardTermCfg(func=iw.lin_vel_z_l2, weight=-0.3),
    "pen_ang_vel_xy": RewardTermCfg(func=iw.ang_vel_xy_l2, weight=-0.45),
    "pen_joint_torque": RewardTermCfg(
      func=joint_torques_l2,
      weight=-0.00008,
      params={"asset_cfg": _all_act_cfg()},
    ),
    "pen_joint_accel": RewardTermCfg(
      func=joint_acc_l2,
      weight=-1.5e-7,
      params={"asset_cfg": _all_joint_cfg()},
    ),
    "pen_action_rate": RewardTermCfg(func=action_rate_l2, weight=-0.1),
    "pen_non_wheel_pos_limits": RewardTermCfg(
      func=joint_pos_limits,
      weight=-2.0,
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
      weight=-14.0,
      params={"asset_cfg": _robot_asset_cfg()},
    ),
    "pen_feet_distance": RewardTermCfg(
      func=iw.feet_distance_isaac,
      weight=-30.0,
      params={
        "min_feet_distance": 0.32,
        "max_feet_distance": 0.35,
        "asset_cfg": _wheel_body_cfg(),
      },
    ),
    "pen_base_height": RewardTermCfg(
      func=iw.base_com_height_isaac,
      weight=-30.0,
      params={"target_height": 0.80, "asset_cfg": _robot_asset_cfg()},
    ),
    "pen_joint_power_l1": RewardTermCfg(
      func=iw.joint_powers_l1,
      weight=-2e-5,
      params={"asset_cfg": _robot_asset_cfg()},
    ),
    "pen_joint_vel_wheel_l2": RewardTermCfg(
      func=joint_vel_l2,
      weight=-5e-3,
      params={"asset_cfg": _wheel_joint_cfg()},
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
      params={"sensor_name": "base_terrain_contact", "force_threshold": 12.0},
    ),
  }

  cfg.curriculum = {}

  cfg.metrics = {}

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False   
    cfg.events.pop("randomize_actuator_gains", None)
    # cfg.events.pop("push_robot", None)

  return cfg


def tron_wf_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Rough terrain variant — Isaac ``WFBlindRoughEnvCfg`` / ``BLIND_ROUGH_TERRAINS_CFG``.

  Uses ``flat + waves + boxes (random grid) + random_rough`` (no pyramid stairs),
  matching ``tron1-rl-isaaclab/.../WF/terrains_cfg.py``.
  """
  cfg = tron_wf_flat_env_cfg(play=play)
  from mjlab.terrains.config import (
    BLIND_ROUGH_TERRAINS_CFG,
    BLIND_ROUGH_TERRAINS_PLAY_CFG,
  )

  assert cfg.scene.terrain is not None
  cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=(
      replace(BLIND_ROUGH_TERRAINS_PLAY_CFG) if play else replace(BLIND_ROUGH_TERRAINS_CFG)
    ),
    max_init_terrain_level=None,
  )
  cfg.sim.nconmax = 70
  cfg.sim.mujoco.ccd_iterations = 500
  cfg.sim.contact_sensor_maxmatch = 500
  cfg.terminations["out_of_terrain_bounds"] = TerminationTermCfg(
    func=vel_mdp.out_of_terrain_bounds,
    time_out=True,
  )

  cfg.curriculum = {
    "terrain_levels": CurriculumTermCfg(
      func=vel_mdp.terrain_levels_vel,
      params={"command_name": "twist"},
    ),
  }

  if play:
    cfg.terminations.pop("out_of_terrain_bounds", None)

  return cfg
