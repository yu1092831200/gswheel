"""Actor MLP with a temporal encoder over stacked observations (Isaac WF–style).

Mirrors the LimX / wheelfoot pattern: flatten ``obs_history_len`` frames of the policy
vector through a small MLP to a low-dimensional latent, concatenate with the current
frame, then run the usual Gaussian policy head.

Isaac also appends commands separately and may detach encoder outputs plus train the
encoder with an auxiliary loss; this module uses a single PPO loss into both encoder
and policy head unless ``encoder_output_detach=True`` (then only terms that still
receive encoder gradients, e.g. none from the policy, unless you add your own loss).
"""

from __future__ import annotations

import copy
from copy import deepcopy

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules import MLP


class HistoryEncoderMlpActor(MLPModel):
  """Expects observation groups ``actor_state`` (current) and ``actor_hist`` (H× flattened)."""

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
    activation: str = "elu",
    obs_normalization: bool = False,
    distribution_cfg: dict | None = None,
    history_encoder_hidden_dims: tuple[int, ...] | list[int] | None = None,
    encoder_out_dim: int | None = None,
    encoder_output_detach: bool | None = None,
  ) -> None:
    if obs_set != "actor":
      raise ValueError("HistoryEncoderMlpActor only supports obs_set='actor'.")
    groups = list(obs_groups[obs_set])
    if groups != ["actor_state", "actor_hist"]:
      raise ValueError(
        "HistoryEncoderMlpActor expects obs_groups['actor'] == "
        "['actor_state', 'actor_hist'], got "
        f"{groups!r}."
      )

    hist_key, state_key = "actor_hist", "actor_state"
    d_hist = obs[hist_key].shape[-1]
    d_state = obs[state_key].shape[-1]
    if d_hist <= 0 or d_state <= 0 or d_hist % d_state != 0:
      raise ValueError(
        f"Bad actor_hist ({d_hist}) / actor_state ({d_state}) dims; "
        "expected actor_hist = H * actor_state."
      )

    enc_hid = (256, 128) if history_encoder_hidden_dims is None else tuple(history_encoder_hidden_dims)
    enc_out = 3 if encoder_out_dim is None else int(encoder_out_dim)

    self._hist_key = hist_key
    self._state_key = state_key
    self._encoder_output_detach = bool(False if encoder_output_detach is None else encoder_output_detach)

    latent_dim = enc_out + d_state
    placeholder = torch.zeros(
      *obs.batch_size,
      latent_dim,
      device=obs[state_key].device,
      dtype=obs[state_key].dtype,
    )
    fake_obs = TensorDict({"_latent_in": placeholder}, batch_size=obs.batch_size)
    fake_groups: dict[str, list[str]] = {obs_set: ["_latent_in"]}

    super().__init__(
      fake_obs,
      fake_groups,
      obs_set,
      output_dim,
      hidden_dims=hidden_dims,
      activation=activation,
      obs_normalization=obs_normalization,
      distribution_cfg=deepcopy(distribution_cfg) if distribution_cfg is not None else None,
    )
    self.obs_groups = groups
    self._history_encoder = MLP(d_hist, enc_out, list(enc_hid), activation)
    self._hist_flat_dim = d_hist
    self._state_dim = d_state

  def as_onnx(self, verbose: bool) -> nn.Module:
    """ONNX export: two inputs ``actor_hist``, ``actor_state`` (same as runtime TensorDict keys)."""
    return _OnnxHistoryEncoderMlpActor(self, verbose)

  def as_jit(self) -> nn.Module:
    """JIT export: single flat input ``[actor_hist | actor_state]`` (concat on dim=-1)."""
    return _JitHistoryEncoderMlpActor(self)

  def get_latent(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state=None,
  ) -> torch.Tensor:
    del masks, hidden_state
    h = self._history_encoder(obs[self._hist_key])
    if self._encoder_output_detach:
      h = h.detach()
    latent = torch.cat([h, obs[self._state_key]], dim=-1)
    return self.obs_normalizer(latent)

  def update_normalization(self, obs: TensorDict) -> None:
    if not self.obs_normalization:
      return
    with torch.no_grad():
      h = self._history_encoder(obs[self._hist_key])
      if self._encoder_output_detach:
        h = h.detach()
      flat = torch.cat([h, obs[self._state_key]], dim=-1)
    self.obs_normalizer.update(flat)  # type: ignore[union-attr]


class _OnnxHistoryEncoderMlpActor(nn.Module):
  """Two-tensor ONNX wrapper (matches training observation groups)."""

  is_recurrent: bool = False

  def __init__(self, model: HistoryEncoderMlpActor, verbose: bool) -> None:
    super().__init__()
    self.verbose = verbose
    self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
    self.history_encoder = copy.deepcopy(model._history_encoder)
    self.mlp = copy.deepcopy(model.mlp)
    if model.distribution is not None:
      self.deterministic_output = model.distribution.as_deterministic_output_module()
    else:
      self.deterministic_output = nn.Identity()
    self._d_hist = model._hist_flat_dim
    self._d_state = model._state_dim

  def forward(self, actor_hist: torch.Tensor, actor_state: torch.Tensor) -> torch.Tensor:
    h = self.history_encoder(actor_hist)
    latent = torch.cat([h, actor_state], dim=-1)
    latent = self.obs_normalizer(latent)
    out = self.mlp(latent)
    return self.deterministic_output(out)

  def get_dummy_inputs(self) -> tuple[torch.Tensor, torch.Tensor]:
    return (
      torch.zeros(1, self._d_hist),
      torch.zeros(1, self._d_state),
    )

  @property
  def input_names(self) -> list[str]:
    return ["actor_hist", "actor_state"]

  @property
  def output_names(self) -> list[str]:
    return ["actions"]


class _JitHistoryEncoderMlpActor(nn.Module):
  """Single flat input for TorchScript (hist then state along last dim)."""

  def __init__(self, model: HistoryEncoderMlpActor) -> None:
    super().__init__()
    self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
    self.history_encoder = copy.deepcopy(model._history_encoder)
    self.mlp = copy.deepcopy(model.mlp)
    if model.distribution is not None:
      self.deterministic_output = model.distribution.as_deterministic_output_module()
    else:
      self.deterministic_output = nn.Identity()
    self._d_hist = model._hist_flat_dim
    self._d_state = model._state_dim

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    hist = x[..., : self._d_hist]
    state = x[..., self._d_hist :]
    h = self.history_encoder(hist)
    latent = torch.cat([h, state], dim=-1)
    latent = self.obs_normalizer(latent)
    out = self.mlp(latent)
    return self.deterministic_output(out)

  @torch.jit.export
  def reset(self) -> None:
    pass
