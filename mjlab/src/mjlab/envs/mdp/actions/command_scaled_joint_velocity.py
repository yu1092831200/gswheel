"""Joint velocity action with mode-dependent blending (e.g. GSWheel two vs four wheels)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp.actions.actions import JointVelocityAction, JointVelocityActionCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class CommandScaledJointVelocityActionCfg(JointVelocityActionCfg):
  """Blend policy velocity with an optional hold law using *scale_command_name*[:,0] as *m*.

  Joints listed in *scaled_joint_names*:

  - *two_wheel_aux_hold*: ``target = m * policy + (1-m) * hold_vel`` with
    ``hold_vel = -aux_hold_kp * (q - q0) - aux_hold_kd * qd`` (clipped), where
    ``q0`` is the entity default joint position.  Matches two-wheel “aux wheels
    home / locked” vs four-wheel “aux wheels driven by policy”.
  - otherwise (legacy): ``target = m * policy`` on those joints only.
  """

  scale_command_name: str
  scaled_joint_names: tuple[str, ...] = ()
  two_wheel_aux_hold: bool = True
  aux_hold_kp: float = 55.0
  aux_hold_kd: float = 4.0
  aux_hold_vel_limit: float | None = 30.0

  def build(self, env: ManagerBasedRlEnv) -> CommandScaledJointVelocityAction:
    return CommandScaledJointVelocityAction(self, env)


class CommandScaledJointVelocityAction(JointVelocityAction):
  cfg: CommandScaledJointVelocityActionCfg

  def __init__(self, cfg: CommandScaledJointVelocityActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self._scaled_cols: list[int] = []
    for name in cfg.scaled_joint_names:
      if name in self._target_names:
        self._scaled_cols.append(self._target_names.index(name))

  def apply_actions(self) -> None:
    if not self._scaled_cols:
      super().apply_actions()
      return

    cmd = self._env.command_manager.get_command(self.cfg.scale_command_name)
    m = cmd[:, 0]
    targets = self._processed_actions.clone()

    if self.cfg.two_wheel_aux_hold:
      q = self._entity.data.joint_pos[:, self._target_ids]
      qd = self._entity.data.joint_vel[:, self._target_ids]
      q0 = self._entity.data.default_joint_pos[:, self._target_ids]
      for i in self._scaled_cols:
        err = q[:, i] - q0[:, i]
        hold = -(self.cfg.aux_hold_kp * err + self.cfg.aux_hold_kd * qd[:, i])
        lim = self.cfg.aux_hold_vel_limit
        if lim is not None:
          hold = torch.clamp(hold, -lim, lim)
        targets[:, i] = m * self._processed_actions[:, i] + (1.0 - m) * hold
    else:
      for i in self._scaled_cols:
        targets[:, i] = m * self._processed_actions[:, i]

    self._entity.set_joint_velocity_target(targets, joint_ids=self._target_ids)
