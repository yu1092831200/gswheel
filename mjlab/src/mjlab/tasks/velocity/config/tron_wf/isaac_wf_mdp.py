"""Isaac Lab–aligned MDP helpers for Tron wheelfoot (LimX ``WFEnvCfg`` / ``WFBlindFlat``).

Velocity *tracking rewards* match Isaac Lab (``track_lin_vel_xy_exp`` / ``track_ang_vel_z_exp``)
via :mod:`mjlab.tasks.velocity.mdp.rewards`. Remaining helpers mirror Isaac wheelfoot / limx MDP
where no mjlab equivalent exists.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.rewards import is_alive as stay_alive
from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import euler_xyz_from_quat, quat_apply_inverse

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT = SceneEntityCfg("robot")

# Wheel joint regex (Isaac: ``wheel_[RL]_Joint``).
_WHEEL_RE = r"wheel_[RL]_Joint"


def joint_pos_rel_exclude_wheel(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT,
  wheel_joint_names: str = _WHEEL_RE,
) -> torch.Tensor:
  """Relative joint positions for a subset of hinges, excluding any wheel matches.

  Respects ``asset_cfg.joint_ids`` after :meth:`SceneEntityCfg.resolve` (e.g. leg-only
  when ``joint_names`` lists leg joints). If ``joint_ids`` is ``slice(None)``, uses
  all non-root joints on the entity, then drops wheels.
  """
  asset: Entity = env.scene[asset_cfg.name]
  wheel_ids, _ = asset.find_joints(wheel_joint_names)
  wheel_set = set(wheel_ids)
  cfg_ids = asset_cfg.joint_ids
  if isinstance(cfg_ids, slice):
    candidate_ids = list(range(asset.num_joints))
  else:
    candidate_ids = list(cfg_ids)
  pos_ids = [i for i in candidate_ids if i not in wheel_set]
  if not pos_ids:
    return torch.zeros(env.num_envs, 0, device=env.device)
  jids = torch.tensor(pos_ids, device=env.device, dtype=torch.long)
  default_joint_pos = asset.data.default_joint_pos
  assert default_joint_pos is not None
  return asset.data.joint_pos[:, jids] - default_joint_pos[:, jids]


def joint_vel_absolute(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  """Isaac critic uses ``joint_vel`` (absolute), not relative."""
  asset: Entity = env.scene[asset_cfg.name]
  jnt_ids = asset_cfg.joint_ids
  return asset.data.joint_vel[:, jnt_ids]


def lin_vel_z_l2(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT) -> torch.Tensor:
  """Penalize base z linear velocity (world frame)."""
  asset: Entity = env.scene[asset_cfg.name]
  vz = asset.data.root_link_lin_vel_w[:, 2]
  return torch.square(vz)


def ang_vel_xy_l2(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT) -> torch.Tensor:
  """Penalize roll/pitch angular velocity (world frame)."""
  asset: Entity = env.scene[asset_cfg.name]
  w = asset.data.root_link_ang_vel_w[:, :2]
  return torch.sum(torch.square(w), dim=1)


def stand_still(
  env: ManagerBasedRlEnv,
  command_name: str = "twist",
  lin_threshold: float = 0.05,
  ang_threshold: float = 0.05,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  """Isaac ``stand_still`` (penalty when command ~0 but base moves)."""
  asset: Entity = env.scene[asset_cfg.name]
  base_lin_vel = asset.data.root_link_lin_vel_w[:, :2]
  base_ang_vel = asset.data.root_link_ang_vel_w[:, 2]
  commands = env.command_manager.get_command(command_name)
  assert commands is not None
  lin_commands = commands[:, :2]
  ang_commands = commands[:, 2]
  reward_lin = torch.sum(
    torch.abs(base_lin_vel)
    * (torch.norm(lin_commands, dim=1, keepdim=True) < lin_threshold),
    dim=-1,
  )
  reward_ang = torch.abs(base_ang_vel) * (torch.abs(ang_commands) < ang_threshold)
  return reward_lin + reward_ang


def leg_symmetry(
  env: ManagerBasedRlEnv,
  std: float,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  """Isaac ``leg_symmetry`` on wheel bodies in base frame."""
  asset: Entity = env.scene[asset_cfg.name]
  feet_pos_w = asset.data.body_link_pos_w[:, asset_cfg.body_ids]
  base_quat = asset.data.root_link_quat_w.unsqueeze(1).expand(-1, feet_pos_w.shape[1], -1)
  base_pos = asset.data.root_link_pos_w.unsqueeze(1).expand_as(feet_pos_w)
  feet_pos_b = quat_apply_inverse(base_quat.reshape(-1, 4), (feet_pos_w - base_pos).reshape(-1, 3))
  feet_pos_b = feet_pos_b.view(feet_pos_w.shape[0], feet_pos_w.shape[1], 3)
  leg_symmetry_err = torch.abs(feet_pos_b[:, 0, 1]) - torch.abs(feet_pos_b[:, 1, 1])
  return torch.exp(-(leg_symmetry_err**2) / (std**2))


def same_feet_x_position(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  """Isaac ``same_feet_x_position`` (absolute x separation in base frame)."""
  asset: Entity = env.scene[asset_cfg.name]
  feet_pos_w = asset.data.body_link_pos_w[:, asset_cfg.body_ids]
  base_quat = asset.data.root_link_quat_w.unsqueeze(1).expand(-1, feet_pos_w.shape[1], -1)
  base_pos = asset.data.root_link_pos_w.unsqueeze(1).expand_as(feet_pos_w)
  feet_pos_b = quat_apply_inverse(base_quat.reshape(-1, 4), (feet_pos_w - base_pos).reshape(-1, 3))
  feet_pos_b = feet_pos_b.view(feet_pos_w.shape[0], feet_pos_w.shape[1], 3)
  return torch.abs(feet_pos_b[:, 0, 0] - feet_pos_b[:, 1, 0])


def feet_lateral_sum_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  """Penalize lateral imbalance: in base frame, left/right wheel ``y`` should be opposite.

  Complements ``leg_symmetry`` (``|y_L|-|y_R|``): when the whole body rolls, both feet can
  still satisfy that metric while ``y_L + y_R`` stays nonzero. Squared sum drives the feet
  centerline toward the sagittal plane and reduces persistent left/right lean.
  """
  asset: Entity = env.scene[asset_cfg.name]
  feet_pos_w = asset.data.body_link_pos_w[:, asset_cfg.body_ids]
  base_quat = asset.data.root_link_quat_w.unsqueeze(1).expand(-1, feet_pos_w.shape[1], -1)
  base_pos = asset.data.root_link_pos_w.unsqueeze(1).expand_as(feet_pos_w)
  feet_pos_b = quat_apply_inverse(base_quat.reshape(-1, 4), (feet_pos_w - base_pos).reshape(-1, 3))
  feet_pos_b = feet_pos_b.view(feet_pos_w.shape[0], feet_pos_w.shape[1], 3)
  lateral_sum = feet_pos_b[:, 0, 1] + feet_pos_b[:, 1, 1]
  return torch.square(lateral_sum)


def feet_distance_isaac(
  env: ManagerBasedRlEnv,
  min_feet_distance: float,
  max_feet_distance: float,
  asset_cfg: SceneEntityCfg = _DEFAULT,
  feet_links_name: tuple[str, ...] = (r"wheel_[RL]_Link",),
) -> torch.Tensor:
  """Isaac ``feet_distance`` (xy distance vs min/max bands)."""
  del feet_links_name  # resolved via asset_cfg.body_ids
  asset: Entity = env.scene[asset_cfg.name]
  feet_pos = asset.data.body_link_pos_w[:, asset_cfg.body_ids]
  d = torch.norm(feet_pos[:, 0, :2] - feet_pos[:, 1, :2], dim=-1)
  r = torch.clip(min_feet_distance - d, 0, 1) + torch.clip(d - max_feet_distance, 0, 1)
  return r


def feet_xy_min_separation_shortfall_sq(
  env: ManagerBasedRlEnv,
  min_feet_distance: float,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  """Squared shortfall when world-frame wheel xy distance is below *min_feet_distance*.

  Unlike :func:`feet_distance_isaac`, this is **not** clipped at 1 m, so gradients stay
  strong when wheels squeeze together (collision risk).
  """
  asset: Entity = env.scene[asset_cfg.name]
  feet_pos = asset.data.body_link_pos_w[:, asset_cfg.body_ids]
  d = torch.norm(feet_pos[:, 0, :2] - feet_pos[:, 1, :2], dim=-1)
  return torch.square(torch.relu(min_feet_distance - d))


def feet_xy_distance_band_shortfall_sq(
  env: ManagerBasedRlEnv,
  min_feet_distance: float,
  max_feet_distance: float,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  """Squared violation when world-frame foot xy distance is outside [*min*, *max*].

  Unclipped (unlike :func:`feet_distance_isaac`), so large deviations from the band
  keep strong gradients on both too-narrow and too-wide stances.
  """
  asset: Entity = env.scene[asset_cfg.name]
  feet_pos = asset.data.body_link_pos_w[:, asset_cfg.body_ids]
  d = torch.norm(feet_pos[:, 0, :2] - feet_pos[:, 1, :2], dim=-1)
  below = torch.square(torch.relu(min_feet_distance - d))
  above = torch.square(torch.relu(d - max_feet_distance))
  return below + above


def feet_lateral_span_shortfall_body_frame(
  env: ManagerBasedRlEnv,
  min_lateral_span_m: float,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  """Penalize small or negative lateral span between primary wheels in the robot base frame.

  With ``body_ids`` ordered (left_wheel_1, right_wheel_1), healthy stance has
  ``y_left > y_right`` so ``span = y_left - y_right`` is positive. Crossing / squeezing
  drives ``span`` below *min_lateral_span_m* (including negative span when feet swap sides).
  """
  asset: Entity = env.scene[asset_cfg.name]
  feet_pos_w = asset.data.body_link_pos_w[:, asset_cfg.body_ids]
  base_quat = asset.data.root_link_quat_w.unsqueeze(1).expand(-1, feet_pos_w.shape[1], -1)
  base_pos = asset.data.root_link_pos_w.unsqueeze(1).expand_as(feet_pos_w)
  feet_pos_b = quat_apply_inverse(base_quat.reshape(-1, 4), (feet_pos_w - base_pos).reshape(-1, 3))
  feet_pos_b = feet_pos_b.view(feet_pos_w.shape[0], feet_pos_w.shape[1], 3)
  span = feet_pos_b[:, 0, 1] - feet_pos_b[:, 1, 1]
  return torch.square(torch.relu(min_lateral_span_m - span))


def base_com_height_isaac(
  env: ManagerBasedRlEnv,
  target_height: float,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  """Isaac ``base_com_height`` (absolute error vs world z)."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.abs(asset.data.root_link_pos_w[:, 2] - target_height)


def root_pitch_l2_w(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  """Squared world-frame pitch (XYZ Euler from root quaternion).

  Use with a negative reward weight to discourage forward/back lean on flat ground.
  Complements :func:`flat_orientation_l2` (projected-gravity XY), which mixes roll
  and pitch in body frame.
  """
  asset: Entity = env.scene[asset_cfg.name]
  _roll, pitch, _yaw = euler_xyz_from_quat(asset.data.root_link_quat_w)
  return pitch * pitch


def joint_powers_l1(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT) -> torch.Tensor:
  """Isaac ``joint_powers_l1`` using actuator forces × joint velocities."""
  asset: Entity = env.scene[asset_cfg.name]
  tau = asset.data.qfrc_actuator
  qd = asset.data.joint_vel
  return torch.sum(torch.abs(tau * qd), dim=1)


def undesired_contacts(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  threshold: float,
) -> torch.Tensor:
  """Penalize contacts on legs/base (Isaac ``undesired_contacts``)."""
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force is None:
    return torch.zeros(env.num_envs, device=env.device)
  f = data.force
  mag = torch.norm(f, dim=-1)
  return torch.sum((mag > threshold).float(), dim=-1)


def isaac_default_joint_pos(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  """Isaac ``robot_joint_pos`` privileged term (returns defaults)."""
  asset: Entity = env.scene[asset_cfg.name]
  d = asset.data.default_joint_pos
  assert d is not None
  return d


def isaac_root_pos_w(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.root_link_pos_w


def isaac_root_vel_w(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.root_link_vel_w


def isaac_qfrc_flat(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.qfrc_actuator.reshape(env.num_envs, -1)


def isaac_joint_acc_flat(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.joint_acc.reshape(env.num_envs, -1)


def isaac_feet_lin_vel_w(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  v = asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids]
  return v.reshape(env.num_envs, -1)


def isaac_wheel_contact_force_flat(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  f = sensor.data.force
  if f is None:
    return torch.zeros(env.num_envs, 0, device=env.device)
  return f.reshape(env.num_envs, -1)


def isaac_body_mass_flat(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  """Privileged masses for all robot bodies (Isaac ``robot_mass``)."""
  asset: Entity = env.scene[asset_cfg.name]
  bid = asset.indexing.body_ids
  return env.sim.model.body_mass[:, bid]


def isaac_body_inertia_flat(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  """Principal inertia per body (Isaac ``robot_inertia``)."""
  asset: Entity = env.scene[asset_cfg.name]
  bid = asset.indexing.body_ids
  return env.sim.model.body_inertia[:, bid].reshape(env.num_envs, -1)


def isaac_geom_friction_flat(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  """Geom friction coefficients (proxy for Isaac material properties)."""
  asset: Entity = env.scene[asset_cfg.name]
  gid = asset.indexing.geom_ids
  return env.sim.model.geom_friction[:, gid].reshape(env.num_envs, -1)


def isaac_actuator_kp_flat(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  """Stiffness (gainprm[...,0]) per actuator (Isaac ``robot_joint_stiffness``)."""
  asset: Entity = env.scene[asset_cfg.name]
  cid = asset.indexing.ctrl_ids
  return env.sim.model.actuator_gainprm[:, cid, 0]


def isaac_actuator_kd_flat(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  """Damping from biasprm (Isaac ``robot_joint_damping``)."""
  asset: Entity = env.scene[asset_cfg.name]
  cid = asset.indexing.ctrl_ids
  return -env.sim.model.actuator_biasprm[:, cid, 2]


class ActionSmoothnessPenaltyIsaac:
  """Isaac ``ActionSmoothnessPenalty`` (second difference of raw actions)."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    del cfg
    self._prev_prev: torch.Tensor | None = None
    self._prev: torch.Tensor | None = None

  def __call__(self, env: ManagerBasedRlEnv, **kwargs) -> torch.Tensor:
    del kwargs
    cur = env.action_manager.action.clone()
    if self._prev is None:
      self._prev = cur
      return torch.zeros(cur.shape[0], device=cur.device)
    if self._prev_prev is None:
      self._prev_prev = self._prev
      self._prev = cur
      return torch.zeros(cur.shape[0], device=cur.device)
    penalty = torch.sum(torch.square(cur - 2 * self._prev + self._prev_prev), dim=1)
    self._prev_prev = self._prev
    self._prev = cur
    startup = env.episode_length_buf < 3
    penalty = penalty.clone()
    penalty[startup] = 0.0
    return penalty

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None or isinstance(env_ids, slice):
      self._prev_prev = None
      self._prev = None
      return
    if self._prev_prev is not None:
      self._prev_prev[env_ids] = 0.0
    if self._prev is not None:
      self._prev[env_ids] = 0.0


def prepare_foot_radius(
  env: ManagerBasedRlEnv,
  foot_radius: float = 0.127,
) -> None:
  """Isaac ``prepare_quantity_for_tron`` (stores foot radius on env)."""
  env._isaac_foot_radius = foot_radius  # noqa: SLF001


def isaac_startup_prepare_tron(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None = None,
  foot_radius: float = 0.127,
) -> None:
  """Startup event: Isaac ``prepare_quantity_for_tron``."""
  del env_ids
  prepare_foot_radius(env, foot_radius=foot_radius)
