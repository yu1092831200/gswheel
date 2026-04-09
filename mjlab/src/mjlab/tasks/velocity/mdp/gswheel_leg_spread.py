"""Reset-time leg spread (joint_left/right_leg_4, _leg_5) for GSWheel training."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.asset_zoo.robots.gswheel.gswheel_constants import (
  GSWHEEL_FOUR_WHEEL_NOMINAL_JOINT_POS,
  GSWHEEL_LEG45_RETRACTED_JOINT_POS,
)
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import sample_uniform

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_GSWHEEL_LEG45_NAMES: tuple[str, ...] = (
  "joint_left_leg_4",
  "joint_left_leg_5",
  "joint_right_leg_4",
  "joint_right_leg_5",
)


def reset_gswheel_leg45_spread(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  asset_cfg: SceneEntityCfg,
  alpha_range: tuple[float, float] = (0.0, 1.0),
) -> None:
  """Domain-randomize initial sim leg_4 / leg_5; keep nominal reference fixed for actions/obs.

  One scalar ``alpha`` per environment drives **all four** hinges, so left/right stay
  bilaterally matched (same deployed spread: ``q_L4 ≈ -q_R4``, ``q_L5 ≈ -q_R5`` as in
  ``pose.yaml``). Angles interpolate between ``GSWHEEL_LEG45_RETRACTED_JOINT_POS``
  (``alpha=0``) and ``GSWHEEL_FOUR_WHEEL_NOMINAL_JOINT_POS`` (``alpha=1``), then only
  sim state is written (zero velocity on those joints).

  **Does not** change ``entity.data.default_joint_pos`` or joint-action offsets: those
  stay at the task nominal (four-wheel). Each control step the policy may still output
  leg position deltas (not limited to reset): larger ``GSWHEEL_LEG_POS_ACTION_SCALE`` on
  leg_4/5 makes runtime reconfiguration feasible. After reset, raw leg actions are zero →
  PD targets start at nominal; ``joint_pos_rel`` reflects spawn vs nominal until the
  policy commands a new spread.

  Place this reset event **after** ``reset_scene_to_default`` in the event dict.
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)

  n = len(env_ids)
  if n == 0:
    return

  entity: Entity = env.scene[asset_cfg.name]
  joint_ids, _ = entity.find_joints(list(_GSWHEEL_LEG45_NAMES), preserve_order=True)
  jids = torch.tensor(joint_ids, device=env.device, dtype=torch.long)

  retract = torch.tensor(
    [GSWHEEL_LEG45_RETRACTED_JOINT_POS[name] for name in _GSWHEEL_LEG45_NAMES],
    device=env.device,
    dtype=torch.float32,
  )
  extended = torch.tensor(
    [GSWHEEL_FOUR_WHEEL_NOMINAL_JOINT_POS[name] for name in _GSWHEEL_LEG45_NAMES],
    device=env.device,
    dtype=torch.float32,
  )

  alpha = sample_uniform(alpha_range[0], alpha_range[1], (n, 1), env.device)
  new_pos = alpha * extended + (1.0 - alpha) * retract

  soft = entity.data.soft_joint_pos_limits
  assert soft is not None
  lo = soft[env_ids][:, jids, 0]
  hi = soft[env_ids][:, jids, 1]
  new_pos = new_pos.clamp(lo, hi)

  zeros_vel = torch.zeros_like(new_pos)
  entity.write_joint_state_to_sim(new_pos, zeros_vel, joint_ids=jids, env_ids=env_ids)
