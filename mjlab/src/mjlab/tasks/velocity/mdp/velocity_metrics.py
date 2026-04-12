"""Scalar metrics for velocity-task logging (tracking, stability, power, smoothness)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import euler_xyz_from_quat

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT = SceneEntityCfg("robot")


def track_lin_vel_xy_mse(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  """MSE of body-frame xy linear velocity vs velocity command (per env)."""
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  err = cmd[:, :2] - asset.data.root_link_lin_vel_b[:, :2]
  return torch.sum(err * err, dim=-1)


def track_ang_vel_z_mse(
  env: ManagerBasedRlEnv,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  """Squared error of body-frame yaw rate vs command."""
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  err = cmd[:, 2] - asset.data.root_link_ang_vel_b[:, 2]
  return err * err


def track_leg_stance_joints_mse(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Sum of squared errors for leg stance joints vs ``default_joint_pos`` (per env)."""
  asset: Entity = env.scene[asset_cfg.name]
  err = (
    asset.data.joint_pos[:, asset_cfg.joint_ids]
    - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
  )
  return torch.sum(err * err, dim=-1)


def base_orientation_shake_ms(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  """Roll/pitch from root quat plus squared yaw angular rate (world), per env.

  Proxy for base oscillation; episode-averaged values are easier to read than raw euler.
  """
  asset: Entity = env.scene[asset_cfg.name]
  quat = asset.data.root_link_quat_w
  roll, pitch, _ = euler_xyz_from_quat(quat)
  wz = asset.data.root_link_ang_vel_w[:, 2]
  return roll * roll + pitch * pitch + wz * wz


def planar_speed_xy_w(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  """Horizontal speed in world frame (m/s)."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.norm(asset.data.root_link_lin_vel_w[:, :2], dim=-1)


def root_height_w(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  """Root link world z (m); drops on falls / base contact."""
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.root_link_pos_w[:, 2]


def wheel_pair_xy_distance_m(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  """Horizontal distance (m) between two body origins in world frame: ``||Δxy||``

  ``asset_cfg`` must select exactly two bodies in fixed (left, right) order, e.g. primary
  or auxiliary wheel links for logging stance width during locomotion / turning.
  """
  asset: Entity = env.scene[asset_cfg.name]
  feet_pos = asset.data.body_link_pos_w[:, asset_cfg.body_ids]
  return torch.norm(feet_pos[:, 0, :2] - feet_pos[:, 1, :2], dim=-1)


def mechanical_power_w(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT,
) -> torch.Tensor:
  """Sum of |actuator force × joint velocity| (mechanical power magnitude)."""
  asset: Entity = env.scene[asset_cfg.name]
  tau = asset.data.qfrc_actuator
  qd = asset.data.joint_vel
  return torch.sum(torch.abs(tau * qd), dim=1)


def mechanical_power_per_planar_speed(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT,
  speed_floor: float = 0.12,
) -> torch.Tensor:
  """Power magnitude divided by planar speed (floor avoids blow-up when nearly static)."""
  p = mechanical_power_w(env, asset_cfg)
  v = planar_speed_xy_w(env, asset_cfg)
  return p / torch.clamp(v, min=speed_floor)


def mean_abs_action_delta(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Mean |a_t - a_{t-1}| over action dims (smoothness / consistency)."""
  a = env.action_manager.action
  p = env.action_manager.prev_action
  return torch.mean(torch.abs(a - p), dim=-1)


def _resolve_sensor_data(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Resolve builtin sensor data by exact name or unique entity-scoped suffix."""
  try:
    sensor = env.scene[sensor_name]
    return sensor.data
  except KeyError:
    matches = [
      name for name in env.scene.sensors.keys() if name.endswith(f"/{sensor_name}")
    ]
    if len(matches) != 1:
      raise
    sensor = env.scene[matches[0]]
    return sensor.data


def builtin_sensor_axis(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  axis: int,
) -> torch.Tensor:
  """One axis from a builtin sensor with shape ``(B, D)``."""
  data = _resolve_sensor_data(env, sensor_name)
  return data[:, axis]


def builtin_sensor_norm(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor:
  """Vector norm of a builtin sensor with shape ``(B, D)``."""
  data = _resolve_sensor_data(env, sensor_name)
  return torch.norm(data, dim=-1)
