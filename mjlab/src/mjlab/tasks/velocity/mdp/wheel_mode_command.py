"""Scalar wheel-mode command (e.g. two-wheel vs four-wheel) for shared policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class BinaryWheelModeCommand(CommandTerm):
  """Resampled scalar mode: ``0`` = two-wheel (aux wheels held home), ``1`` = four-wheel."""

  cfg: BinaryWheelModeCommandCfg

  def __init__(self, cfg: BinaryWheelModeCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.mode = torch.zeros(self.num_envs, 1, device=self.device, dtype=torch.float32)

  @property
  def command(self) -> torch.Tensor:
    return self.mode

  def _update_metrics(self) -> None:
    pass

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
      return
    r = torch.rand(len(env_ids), device=self.device)
    four = r < self.cfg.rel_four_wheel_envs
    self.mode[env_ids, 0] = four.to(dtype=torch.float32)

  def _update_command(self) -> None:
    pass


@dataclass(kw_only=True)
class BinaryWheelModeCommandCfg(CommandTermCfg):
  """On resample, each env draws mode 1 with probability *rel_four_wheel_envs*."""

  rel_four_wheel_envs: float = 0.35

  def build(self, env: ManagerBasedRlEnv) -> BinaryWheelModeCommand:
    return BinaryWheelModeCommand(self, env)
