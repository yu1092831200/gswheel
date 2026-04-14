from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  wrap_to_pi,
)

if TYPE_CHECKING:
  import viser

  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer

# Native / Viser play: step size for manual twist nudges (m/s and rad/s).
NATIVE_PLAY_TWIST_NUDGE_DV: float = 0.05
NATIVE_PLAY_TWIST_NUDGE_DW: float = 0.05


class UniformVelocityCommand(CommandTerm):
  cfg: UniformVelocityCommandCfg

  def __init__(self, cfg: UniformVelocityCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)

    if self.cfg.heading_command and self.cfg.ranges.heading is None:
      raise ValueError("heading_command=True but ranges.heading is set to None.")
    if self.cfg.ranges.heading and not self.cfg.heading_command:
      raise ValueError("ranges.heading is set but heading_command=False.")

    self.robot: Entity = env.scene[cfg.entity_name]

    self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)
    self.vel_command_w = torch.zeros(self.num_envs, 3, device=self.device)
    self.heading_target = torch.zeros(self.num_envs, device=self.device)
    self.heading_error = torch.zeros(self.num_envs, device=self.device)
    self.is_heading_env = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self.is_standing_env = torch.zeros_like(self.is_heading_env)
    self.is_world_env = torch.zeros_like(self.is_heading_env)
    self.is_forward_env = torch.zeros_like(self.is_heading_env)
    self.is_spin_in_place_env = torch.zeros_like(self.is_heading_env)

    self.metrics["error_vel_xy"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["error_vel_yaw"] = torch.zeros(self.num_envs, device=self.device)
    # Per-env RL-step count since last reset; used to turn running sums into means
    # when logging episode metrics (sums alone grow with episode length).
    self._twist_metric_n_steps = torch.zeros(
      self.num_envs, device=self.device, dtype=torch.long
    )

    # Set by create_gui() when the viewer is active.
    self._joystick_enabled: viser.GuiCheckboxHandle | None = None
    self._joystick_sliders: list[viser.GuiSliderHandle] = []
    self._joystick_get_env_idx: Callable[[], int] | None = None

    self._track_hold_extra_acc = torch.zeros(self.num_envs, device=self.device)
    # Play / MuJoCo native viewer: full body-frame twist override [vx, vy, wz] for selected env.
    self._native_play_override_active = torch.zeros(
      self.num_envs, dtype=torch.bool, device=self.device
    )
    self._native_play_override_b = torch.zeros(self.num_envs, 3, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    return self.vel_command_b

  def _update_metrics(self) -> None:
    max_command_time = self.cfg.resampling_time_range[1]
    max_command_step = max_command_time / self._env.step_dt
    self.metrics["error_vel_xy"] += (
      torch.norm(
        self.vel_command_b[:, :2] - self.robot.data.root_link_lin_vel_b[:, :2], dim=-1
      )
      / max_command_step
    )
    self.metrics["error_vel_yaw"] += (
      torch.abs(self.vel_command_b[:, 2] - self.robot.data.root_link_ang_vel_b[:, 2])
      / max_command_step
    )
    self._twist_metric_n_steps += 1

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    r = torch.empty(len(env_ids), device=self.device)
    self.vel_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.lin_vel_x)
    self.vel_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.lin_vel_y)
    self.vel_command_b[env_ids, 2] = r.uniform_(*self.cfg.ranges.ang_vel_z)
    if self.cfg.heading_command:
      assert self.cfg.ranges.heading is not None
      self.heading_target[env_ids] = r.uniform_(*self.cfg.ranges.heading)
      self.is_heading_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_heading_envs
    self.is_standing_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_standing_envs

    # Randomly assign world-frame envs.
    self.is_world_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_world_envs
    # Copy sampled velocities as world-frame reference for world envs.
    self.vel_command_w[env_ids] = self.vel_command_b[env_ids]

    # Forward-only envs: positive lin_vel_x, zero lateral and angular.
    self.is_forward_env[env_ids] = r.uniform_(0.0, 1.0) <= self.cfg.rel_forward_envs
    fwd_ids = env_ids[self.is_forward_env[env_ids]]
    if len(fwd_ids) > 0:
      self.vel_command_b[fwd_ids, 0] = (
        self.vel_command_b[fwd_ids, 0].abs().clamp(min=0.3)
      )
      self.vel_command_b[fwd_ids, 1] = 0.0
      self.vel_command_b[fwd_ids, 2] = 0.0

    # Pure yaw / heading tracking with zero body-frame linear command (differential spin).
    self.is_spin_in_place_env[env_ids] = r.uniform_(0.0, 1.0) <= float(
      self.cfg.rel_spin_in_place_envs
    )
    self.is_spin_in_place_env[env_ids] &= ~self.is_standing_env[env_ids]
    self.is_spin_in_place_env[env_ids] &= ~self.is_forward_env[env_ids]
    spin_ids = env_ids[self.is_spin_in_place_env[env_ids]]
    if len(spin_ids) > 0:
      self.vel_command_b[spin_ids, 0] = 0.0
      self.vel_command_b[spin_ids, 1] = 0.0
      self.vel_command_w[spin_ids, 0] = 0.0
      self.vel_command_w[spin_ids, 1] = 0.0

    init_vel_mask = r.uniform_(0.0, 1.0) < self.cfg.init_velocity_prob
    init_vel_env_ids = env_ids[init_vel_mask]
    if len(init_vel_env_ids) > 0:
      root_pos = self.robot.data.root_link_pos_w[init_vel_env_ids]
      root_quat = self.robot.data.root_link_quat_w[init_vel_env_ids]
      lin_vel_b = self.robot.data.root_link_lin_vel_b[init_vel_env_ids]
      lin_vel_b[:, :2] = self.vel_command_b[init_vel_env_ids, :2]
      root_lin_vel_w = quat_apply(root_quat, lin_vel_b)
      root_ang_vel_b = self.robot.data.root_link_ang_vel_b[init_vel_env_ids]
      root_ang_vel_b[:, 2] = self.vel_command_b[init_vel_env_ids, 2]
      root_state = torch.cat(
        [root_pos, root_quat, root_lin_vel_w, root_ang_vel_b], dim=-1
      )
      self.robot.write_root_state_to_sim(root_state, init_vel_env_ids)

  def _within_track_tol(self, env_ids: torch.Tensor) -> torch.Tensor:
    """Body-frame twist tracking: linear xy norm + |yaw rate| vs command."""
    cmd = self.vel_command_b[env_ids]
    lin_v = self.robot.data.root_link_lin_vel_b[env_ids, :2]
    ang_v = self.robot.data.root_link_ang_vel_b[env_ids, 2]
    lin_err = torch.norm(cmd[:, :2] - lin_v, dim=-1)
    ang_err = torch.abs(cmd[:, 2] - ang_v)
    return (lin_err <= self.cfg.track_lin_vel_tol_mps) & (
      ang_err <= self.cfg.track_ang_vel_tol_rps
    )

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    if isinstance(env_ids, torch.Tensor) and env_ids.numel() > 0:
      self._native_play_override_active[env_ids] = False
      self._native_play_override_b[env_ids] = 0.0
      self._track_hold_extra_acc[env_ids] = 0.0
      n = self._twist_metric_n_steps[env_ids].clamp(min=1)
      n_f = n.to(
        dtype=self.metrics["error_vel_xy"].dtype, device=self.metrics["error_vel_xy"].device
      )
      self.metrics["error_vel_xy"][env_ids] /= n_f
      self.metrics["error_vel_yaw"][env_ids] /= n_f
    extras = super().reset(env_ids)
    if isinstance(env_ids, torch.Tensor) and env_ids.numel() > 0:
      self._twist_metric_n_steps[env_ids] = 0
    return extras

  def compute(self, dt: float) -> None:
    """Like :meth:`CommandTerm.compute` but optional hold until twist is tracked."""
    self._update_metrics()
    self.time_left -= dt
    resample_env_ids = (self.time_left <= 0.0).nonzero(as_tuple=False).flatten()
    if len(resample_env_ids) > 0:
      if self.cfg.hold_until_tracked:
        ok = self._within_track_tol(resample_env_ids)
        defer = resample_env_ids[~ok]
        ready_parts: list[torch.Tensor] = []
        if ok.any():
          ready_parts.append(resample_env_ids[ok])
        if len(defer) > 0:
          self._track_hold_extra_acc[defer] += self.cfg.resample_hold_extend_s
          reached_cap = self._track_hold_extra_acc[defer] >= self.cfg.track_hold_max_extra_s
          force_ids = defer[reached_cap]
          extend_ids = defer[~reached_cap]
          if len(extend_ids) > 0:
            self.time_left[extend_ids] += self.cfg.resample_hold_extend_s
          if len(force_ids) > 0:
            ready_parts.append(force_ids)
        if ready_parts:
          ready = torch.cat(ready_parts, dim=0).unique()
          self._resample(ready)
          self._track_hold_extra_acc[ready] = 0.0
      else:
        self._resample(resample_env_ids)
    self._update_command()
    if self._joystick_enabled is not None and self._joystick_enabled.value:
      assert self._joystick_get_env_idx is not None
      idx = self._joystick_get_env_idx()
      for i, s in enumerate(self._joystick_sliders):
        self.vel_command_b[idx, i] = s.value
    self._apply_native_play_override()

  def set_native_play_spin_in_place(self, env_id: int, omega_z: float | None) -> None:
    """Override twist to in-place spin (:math:`v_x=v_y=0`) or clear and use normal command logic."""
    if omega_z is None:
      self._native_play_override_active[env_id] = False
      self._native_play_override_b[env_id] = 0.0
      return
    lo, hi = self.cfg.ranges.ang_vel_z
    lo_f, hi_f = float(lo), float(hi)
    w_lo, w_hi = (lo_f, hi_f) if lo_f <= hi_f else (hi_f, lo_f)
    w = float(min(max(omega_z, w_lo), w_hi))
    self._native_play_override_active[env_id] = True
    self._native_play_override_b[env_id, 0] = 0.0
    self._native_play_override_b[env_id, 1] = 0.0
    self._native_play_override_b[env_id, 2] = w

  def nudge_native_play_twist(self, env_id: int, dvx: float, dvy: float, dwz: float) -> None:
    """Increment manual twist in body frame; clamp to ``cfg.ranges``. Seeds from current command if new."""
    if not self._native_play_override_active[env_id]:
      self._native_play_override_b[env_id] = self.vel_command_b[env_id].detach().clone()
      self._native_play_override_active[env_id] = True
    b = self._native_play_override_b[env_id]
    b[0] = b[0] + dvx
    b[1] = b[1] + dvy
    b[2] = b[2] + dwz
    rng = self.cfg.ranges
    lx0, lx1 = float(rng.lin_vel_x[0]), float(rng.lin_vel_x[1])
    ly0, ly1 = float(rng.lin_vel_y[0]), float(rng.lin_vel_y[1])
    w0, w1 = float(rng.ang_vel_z[0]), float(rng.ang_vel_z[1])
    b[0] = torch.clamp(b[0], min=min(lx0, lx1), max=max(lx0, lx1))
    b[1] = torch.clamp(b[1], min=min(ly0, ly1), max=max(ly0, ly1))
    b[2] = torch.clamp(b[2], min=min(w0, w1), max=max(w0, w1))

  def zero_native_play_twist_target(self, env_id: int) -> None:
    """Keep manual override on but set commanded twist to zero (full stop target)."""
    self._native_play_override_active[env_id] = True
    self._native_play_override_b[env_id] = 0.0

  def _apply_native_play_override(self) -> None:
    if not self._native_play_override_active.any():
      return
    m = self._native_play_override_active
    self.vel_command_b[m] = self._native_play_override_b[m]
    self.vel_command_w[m] = self.vel_command_b[m]

  def _update_command(self) -> None:
    if self.cfg.heading_command:
      self.heading_error = wrap_to_pi(self.heading_target - self.robot.data.heading_w)
      env_ids = self.is_heading_env.nonzero(as_tuple=False).flatten()
      self.vel_command_b[env_ids, 2] = torch.clip(
        self.cfg.heading_control_stiffness * self.heading_error[env_ids],
        min=self.cfg.ranges.ang_vel_z[0],
        max=self.cfg.ranges.ang_vel_z[1],
      )
    # World-frame envs: rotate world-frame linear vel into body frame.
    if self.is_world_env.any():
      w_ids = self.is_world_env.nonzero(as_tuple=False).flatten()
      heading = self.robot.data.heading_w[w_ids]
      cos_h = torch.cos(heading)
      sin_h = torch.sin(heading)
      vx_w = self.vel_command_w[w_ids, 0]
      vy_w = self.vel_command_w[w_ids, 1]
      self.vel_command_b[w_ids, 0] = cos_h * vx_w + sin_h * vy_w
      self.vel_command_b[w_ids, 1] = -sin_h * vx_w + cos_h * vy_w

    standing_env_ids = self.is_standing_env.nonzero(as_tuple=False).flatten()
    self.vel_command_b[standing_env_ids, :] = 0.0
    self.vel_command_w[standing_env_ids, :] = 0.0

    spin_mask = self.is_spin_in_place_env & ~self.is_standing_env
    if spin_mask.any():
      self.vel_command_b[spin_mask, 0] = 0.0
      self.vel_command_b[spin_mask, 1] = 0.0
      self.vel_command_w[spin_mask, 0] = 0.0
      self.vel_command_w[spin_mask, 1] = 0.0

  # GUI.

  def create_gui(
    self,
    name: str,
    server: viser.ViserServer,
    get_env_idx: Callable[[], int],
    on_change: Callable[[], None] | None = None,
    request_action: Callable[[str, Any], None] | None = None,
  ) -> None:
    """Create velocity joystick sliders in the Viser viewer."""
    from viser import Icon

    ranges = self.cfg.ranges

    axes = [
      ("lin_vel_x", ranges.lin_vel_x[1]),
      ("lin_vel_y", ranges.lin_vel_y[1]),
      ("ang_vel_z", ranges.ang_vel_z[1]),
    ]
    sliders: list = []

    with server.gui.add_folder(name.capitalize()):
      enabled = server.gui.add_checkbox("Enable", initial_value=False)

      for label, max_val in axes:
        max_val_f = float(max_val)
        # Viser requires min <= initial_value <= max. Training ranges may use a
        # zero half-span (e.g. lin_vel_y=(0, 0)); max slider min must allow 0.
        max_cap_lo, max_cap_hi = 0.0, 10.0
        max_input_init = min(max_cap_hi, max(max_cap_lo, max_val_f))
        max_input = server.gui.add_slider(
          f"Max {label}",
          initial_value=max_input_init,
          step=0.1,
          min=max_cap_lo,
          max=max_cap_hi,
        )
        slider = server.gui.add_slider(
          label,
          min=-max_val_f,
          max=max_val_f,
          step=0.05,
          initial_value=0.0,
        )

        @max_input.on_update
        def _(_ev, _s=slider, _m=max_input) -> None:
          _s.min = -_m.value
          _s.max = _m.value

        sliders.append(slider)

      zero_btn = server.gui.add_button("Zero", icon=Icon.SQUARE_X)

      @zero_btn.on_click
      def _(_) -> None:
        for s in sliders:
          s.value = 0.0

      if request_action is not None:
        spin_btns = server.gui.add_button_group(
          "",
          options=["Spin CCW", "Spin CW", "Auto twist"],
        )

        @spin_btns.on_click
        def _spin(event) -> None:
          v = event.target.value
          if v == "Spin CCW":
            request_action("TWIST_IN_PLACE_CCW", None)
          elif v == "Spin CW":
            request_action("TWIST_IN_PLACE_CW", None)
          else:
            request_action("TWIST_IN_PLACE_OFF", None)

        dv, dw = NATIVE_PLAY_TWIST_NUDGE_DV, NATIVE_PLAY_TWIST_NUDGE_DW
        nudge_btns = server.gui.add_button_group(
          "",
          options=[
            f"Vx+ {dv}",
            f"Vx- {dv}",
            f"Vy+ {dv}",
            f"Vy- {dv}",
            f"Wz+ {dw}",
            f"Wz- {dw}",
            "Twist zero",
          ],
        )

        @nudge_btns.on_click
        def _nudge(event) -> None:
          v = event.target.value
          if v.startswith("Vx+"):
            request_action("CUSTOM", {"twist_nudge": (dv, 0.0, 0.0)})
          elif v.startswith("Vx-"):
            request_action("CUSTOM", {"twist_nudge": (-dv, 0.0, 0.0)})
          elif v.startswith("Vy+"):
            request_action("CUSTOM", {"twist_nudge": (0.0, dv, 0.0)})
          elif v.startswith("Vy-"):
            request_action("CUSTOM", {"twist_nudge": (0.0, -dv, 0.0)})
          elif v.startswith("Wz+"):
            request_action("CUSTOM", {"twist_nudge": (0.0, 0.0, dw)})
          elif v.startswith("Wz-"):
            request_action("CUSTOM", {"twist_nudge": (0.0, 0.0, -dw)})
          elif v == "Twist zero":
            request_action("CUSTOM", {"twist_manual_zero": True})

    # Store GUI state for compute() override.
    self._joystick_enabled = enabled
    self._joystick_sliders = sliders
    self._joystick_get_env_idx = get_env_idx

  # Visualization.

  def _debug_vis_impl(self, visualizer: "DebugVisualizer") -> None:
    """Draw twist command vs actual velocity (body frame) with a short text legend.

    Linear command has no *vz* component; yaw rate *wz* is drawn along body +Y so it
    reads as in-plane turning, not vertical linear speed.
    """
    env_indices = list(visualizer.get_env_indices(self.num_envs))
    if not env_indices:
      return

    cmds = self.command.cpu().numpy()
    base_pos_ws = self.robot.data.root_link_pos_w.cpu().numpy()
    base_quat_w = self.robot.data.root_link_quat_w
    base_mat_ws = matrix_from_quat(base_quat_w).cpu().numpy()
    lin_vel_bs = self.robot.data.root_link_lin_vel_b.cpu().numpy()
    ang_vel_bs = self.robot.data.root_link_ang_vel_b.cpu().numpy()

    scale = self.cfg.viz.scale
    z_offset = self.cfg.viz.z_offset
    # Map yaw rate (rad/s) to arrow extent along body Y (horizontal when upright).
    omega_line_scale = scale * 0.22
    ms = float(visualizer.meansize)
    label_h = max(0.04, ms * 0.11)
    legend_env = env_indices[0]

    for batch in env_indices:
      base_pos_w = base_pos_ws[batch]
      base_mat_w = base_mat_ws[batch]
      cmd = cmds[batch]
      lin_vel_b = lin_vel_bs[batch]
      ang_vel_b = ang_vel_bs[batch]

      if np.linalg.norm(base_pos_w) < 1e-6:
        continue

      def local_to_world(
        vec: np.ndarray, pos: np.ndarray = base_pos_w, mat: np.ndarray = base_mat_w
      ) -> np.ndarray:
        return pos + mat @ vec

      anchor_b = np.array([0.0, 0.0, z_offset]) * scale

      # Command linear (blue): body vx, vy only — no vz command.
      cmd_lin_from = local_to_world(anchor_b)
      cmd_lin_to = local_to_world(np.array([cmd[0], cmd[1], z_offset]) * scale)
      visualizer.add_arrow(
        cmd_lin_from, cmd_lin_to, color=(0.2, 0.2, 0.6, 0.6), width=0.015
      )

      # Command yaw rate (green): along body +Y, not +Z (avoids confusion with vz).
      cmd_ang_from = cmd_lin_from
      cmd_ang_to = local_to_world(
        np.array([0.0, float(cmd[2]) * omega_line_scale, z_offset * scale])
      )
      if np.linalg.norm(cmd_ang_to - cmd_ang_from) > 1e-5:
        visualizer.add_arrow(
          cmd_ang_from, cmd_ang_to, color=(0.2, 0.6, 0.2, 0.6), width=0.015
        )

      # Actual linear (cyan).
      act_lin_from = local_to_world(anchor_b)
      act_lin_to = local_to_world(
        np.array([lin_vel_b[0], lin_vel_b[1], z_offset]) * scale
      )
      visualizer.add_arrow(
        act_lin_from, act_lin_to, color=(0.0, 0.6, 1.0, 0.7), width=0.015
      )

      # Actual yaw rate (magenta): distinct from command green and actual cyan.
      act_ang_from = act_lin_from
      act_ang_to = local_to_world(
        np.array([0.0, float(ang_vel_b[2]) * omega_line_scale, z_offset * scale])
      )
      if np.linalg.norm(act_ang_to - act_ang_from) > 1e-5:
        visualizer.add_arrow(
          act_ang_from, act_ang_to, color=(0.85, 0.15, 0.95, 0.85), width=0.015
        )

      if batch != legend_env:
        continue

      leg0 = base_pos_w + base_mat_w @ (np.array([1.15, 0.0, 0.55]) * ms)
      dz = np.array([0.0, 0.0, -0.08 * ms])
      legend_lines = (
        "Twist 可视化（机体系）",
        "无线速度 vz 指令，仅 vx、vy、偏航角速度 wz",
        "蓝 = 指令线速度 (vx, vy)",
        "绿 = 指令偏航率 wz（沿机身 Y，非竖直速度）",
        "青 = 实际线速度 (vx, vy)",
        "品红 = 实际偏航率 wz",
      )
      for i, line in enumerate(legend_lines):
        visualizer.add_label(
          leg0 + dz * i,
          line,
          font_scene_height=label_h,
          anchor="top-left",
        )


def apply_uniform_twist_play_preset(env: Any, env_idx: int, preset: str) -> bool:
  """Play / inference: set ``twist`` to in-place spin or resume automatic resampling.

  Args:
    env: Unwrapped :class:`~mjlab.envs.manager_based_rl_env.ManagerBasedRlEnv`.
    env_idx: Environment index to modify.
    preset: One of ``spin_ccw``, ``spin_cw``, ``off``.

  Returns:
    True if a ``UniformVelocityCommand`` term named ``twist`` was updated.
  """
  cm = getattr(env, "command_manager", None)
  if cm is None or "twist" not in cm.active_terms:
    return False
  term = cm.get_term("twist")
  setter = getattr(term, "set_native_play_spin_in_place", None)
  if setter is None:
    return False
  if preset == "off":
    setter(env_idx, None)
    return True
  lo, hi = term.cfg.ranges.ang_vel_z
  lo_f, hi_f = float(lo), float(hi)
  wmax = max(abs(lo_f), abs(hi_f))
  mag = float(wmax * 0.85)
  if preset == "spin_ccw":
    setter(env_idx, mag)
  elif preset == "spin_cw":
    setter(env_idx, -mag)
  else:
    return False
  return True


def apply_uniform_twist_nudge(
  env: Any, env_idx: int, dvx: float, dvy: float, dwz: float
) -> bool:
  """Play: nudge body-frame twist command (enters manual override if needed)."""
  cm = getattr(env, "command_manager", None)
  if cm is None or "twist" not in cm.active_terms:
    return False
  term = cm.get_term("twist")
  fn = getattr(term, "nudge_native_play_twist", None)
  if fn is None:
    return False
  fn(env_idx, dvx, dvy, dwz)
  return True


def apply_uniform_twist_zero_manual_target(env: Any, env_idx: int) -> bool:
  """Play: manual override with zero twist (vx, vy, wz all 0); override stays active."""
  cm = getattr(env, "command_manager", None)
  if cm is None or "twist" not in cm.active_terms:
    return False
  term = cm.get_term("twist")
  fn = getattr(term, "zero_native_play_twist_target", None)
  if fn is None:
    return False
  fn(env_idx)
  return True


@dataclass(kw_only=True)
class UniformVelocityCommandCfg(CommandTermCfg):
  entity_name: str
  heading_command: bool = False
  heading_control_stiffness: float = 1.0
  rel_standing_envs: float = 0.0
  rel_heading_envs: float = 1.0
  rel_world_envs: float = 0.0
  """Fraction of environments that use world-frame velocity commands.
  World-frame envs sample linear velocity in world frame and rotate to body
  frame each step, so the command direction stays fixed in the world."""
  rel_forward_envs: float = 0.0
  """Fraction of environments that receive forward-only commands (positive
  lin_vel_x, zero lin_vel_y and ang_vel_z). Increases training coverage for
  straight-line walking, which is important for stair climbing."""
  rel_spin_in_place_envs: float = 0.0
  """Fraction of environments with **zero** commanded body-frame linear velocity
  (``vx=vy=0``) while still tracking heading / yaw rate—trains true in-place spin
  without a sampled forward command that causes arcing."""
  init_velocity_prob: float = 0.0
  hold_until_tracked: bool = False
  """If True, when the resample timer expires, keep the command until body-frame twist is
  within tolerances (or until :attr:`track_hold_max_extra_s` of extra wait elapses per env).
  """
  track_lin_vel_tol_mps: float = 0.15
  """Max 2-norm error (m/s) on body-frame ``vx, vy`` vs command to count as tracked."""
  track_ang_vel_tol_rps: float = 0.2
  """Max absolute error (rad/s) on body-frame yaw rate vs command to count as tracked."""
  resample_hold_extend_s: float = 0.8
  """When not yet tracked, extend the timer by this many seconds (per defer event)."""
  track_hold_max_extra_s: float = 24.0
  """After this much accumulated extra wait (s) without tracking, resample anyway."""

  @dataclass
  class Ranges:
    lin_vel_x: tuple[float, float]
    lin_vel_y: tuple[float, float]
    ang_vel_z: tuple[float, float]
    heading: tuple[float, float] | None = None

  ranges: Ranges

  @dataclass
  class VizCfg:
    z_offset: float = 0.2
    scale: float = 0.5

  viz: VizCfg = field(default_factory=VizCfg)

  def build(self, env: ManagerBasedRlEnv) -> UniformVelocityCommand:
    return UniformVelocityCommand(self, env)

  def __post_init__(self):
    if self.heading_command and self.ranges.heading is None:
      raise ValueError(
        "The velocity command has heading commands active (heading_command=True) but "
        "the `ranges.heading` parameter is set to None."
      )
