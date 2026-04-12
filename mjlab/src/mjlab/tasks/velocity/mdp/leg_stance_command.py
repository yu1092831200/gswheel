"""Leg stance command for GSWheel: compact (leg_4/5 neutral) vs four-wheel spread."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.asset_zoo.robots.gswheel.gswheel_constants import (
  GSWHEEL_FOUR_WHEEL_NOMINAL_JOINT_POS,
  GSWHEEL_LEG45_RETRACTED_JOINT_POS,
  GSWHEEL_STANCE_SHAPE_JOINT_NAMES,
)
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class GswheelLegStanceCommand(CommandTerm):
  """Scalar stance: ``0`` = compact (leg_4/5 neutral + aux ``wheel_2`` tucked), ``1`` = spread.

  On each resample (including env reset), updates ``entity.data.default_joint_pos`` for
  :data:`GSWHEEL_STANCE_SHAPE_JOINT_NAMES` in one shot so auxiliary wheels retract/extend
  together with the leg spread, then refreshes the ``joint_pos`` action default offset.
  """

  cfg: GswheelLegStanceCommandCfg

  def __init__(self, cfg: GswheelLegStanceCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.mode = torch.zeros(self.num_envs, 1, device=self.device, dtype=torch.float32)
    self._entity = env.scene[cfg.entity_name]
    name_to_idx = {n: i for i, n in enumerate(self._entity.joint_names)}
    self._stance_joint_ids = torch.tensor(
      [name_to_idx[n] for n in GSWHEEL_STANCE_SHAPE_JOINT_NAMES],
      device=self.device,
      dtype=torch.long,
    )
    self._spread_vals = torch.tensor(
      [GSWHEEL_FOUR_WHEEL_NOMINAL_JOINT_POS[n] for n in GSWHEEL_STANCE_SHAPE_JOINT_NAMES],
      device=self.device,
      dtype=torch.float32,
    )
    self._compact_vals = torch.tensor(
      [GSWHEEL_LEG45_RETRACTED_JOINT_POS[n] for n in GSWHEEL_STANCE_SHAPE_JOINT_NAMES],
      device=self.device,
      dtype=torch.float32,
    )

  @property
  def command(self) -> torch.Tensor:
    return self.mode

  def _update_metrics(self) -> None:
    pass

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
      return
    r = torch.rand(len(env_ids), device=self.device)
    spread = r < self.cfg.rel_spread_envs
    self.mode[env_ids, 0] = spread.to(dtype=torch.float32)
    self._apply_stance_to_defaults(env_ids)

  def _apply_stance_to_defaults(self, env_ids: torch.Tensor) -> None:
    is_spread = (self.mode[env_ids, 0] > 0.5).unsqueeze(1).to(self._spread_vals.dtype)
    targets = (1.0 - is_spread) * self._compact_vals + is_spread * self._spread_vals
    djp = self._entity.data.default_joint_pos
    rows = djp[env_ids].clone()
    rows[:, self._stance_joint_ids] = targets
    djp[env_ids] = rows
    self._refresh_joint_pos_offset(env_ids)

  def _refresh_joint_pos_offset(self, env_ids: torch.Tensor) -> None:
    am = self._env.action_manager
    if "joint_pos" not in am.active_terms:
      return
    term = am.get_term("joint_pos")
    refresh = getattr(term, "refresh_default_offset", None)
    if refresh is not None:
      refresh(env_ids)

  def _update_command(self) -> None:
    pass


@dataclass(kw_only=True)
class GswheelLegStanceCommandCfg(CommandTermCfg):
  """On each resample, each env uses spread stance with probability *rel_spread_envs*."""

  entity_name: str = "robot"
  rel_spread_envs: float = 0.5

  def build(self, env: ManagerBasedRlEnv) -> GswheelLegStanceCommand:
    return GswheelLegStanceCommand(self, env)
