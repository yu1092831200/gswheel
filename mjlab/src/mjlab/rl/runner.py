import inspect
import logging
import os
from pathlib import Path

import torch
import torch.nn as nn
from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner

from mjlab.rl.training_log import append_training_iteration_jsonl
from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper


_ACTOR_HISTORY_ENCODER_KEYS = frozenset({
  "history_encoder_hidden_dims",
  "encoder_out_dim",
  "encoder_output_detach",
})
_HISTORY_ENCODER_CLASS = "mjlab.rl.models.history_encoder_mlp_actor.HistoryEncoderMlpActor"


def _prune_actor_cfg_for_standard_mlp(train_cfg: dict) -> None:
  """Drop HistoryEncoder-only keys so ``rsl_rl.MLPModel`` does not get unknown kwargs."""
  actor = train_cfg.get("actor")
  if not isinstance(actor, dict):
    return
  if actor.get("class_name", "MLPModel") == _HISTORY_ENCODER_CLASS:
    pass
  else:
    for k in _ACTOR_HISTORY_ENCODER_KEYS:
      actor.pop(k, None)
  # ``RslRlModelCfg`` adds the same optional fields to critic defaults; critic is always MLPModel.
  critic = train_cfg.get("critic")
  if isinstance(critic, dict):
    for k in _ACTOR_HISTORY_ENCODER_KEYS:
      critic.pop(k, None)


def _prune_algorithm_cfg_for_installed_ppo(train_cfg: dict) -> None:
  """Remove algorithm keys that this rsl_rl ``PPO`` does not accept.

  Older Isaac Lab / custom configs sometimes set ``learning_rate_min`` (and
  similar) on the algorithm dict; :meth:`PPO.construct_algorithm` forwards
  ``**cfg[\"algorithm\"]`` and raises ``TypeError`` if extras remain.
  """
  alg = train_cfg.get("algorithm")
  if not isinstance(alg, dict):
    return
  ppo_params = set(inspect.signature(PPO.__init__).parameters) - {
    "self",
    "actor",
    "critic",
    "storage",
    "device",
    "multi_gpu_cfg",
  }
  # Consumed inside construct_algorithm before ``PPO(..., **algorithm)``.
  kept_meta = {"class_name", "share_cnn_encoders"}
  allowed = ppo_params | kept_meta
  for key in list(alg.keys()):
    if key not in allowed:
      alg.pop(key, None)


class MjlabOnPolicyRunner(OnPolicyRunner):
  """Base runner that persists environment state across checkpoints."""

  env: RslRlVecEnvWrapper

  def __init__(
    self,
    env: VecEnv,
    train_cfg: dict,
    log_dir: str | None = None,
    device: str = "cpu",
  ) -> None:
    # Strip None-valued optional configs so MLPModel doesn't receive them.
    for key in ("actor", "critic"):
      if key in train_cfg:
        for opt in ("cnn_cfg", "distribution_cfg"):
          if train_cfg[key].get(opt) is None:
            train_cfg[key].pop(opt, None)
        if train_cfg[key].get("rnn_type") is None:
          for opt in ("rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
            train_cfg[key].pop(opt, None)
    _prune_algorithm_cfg_for_installed_ppo(train_cfg)
    _prune_actor_cfg_for_standard_mlp(train_cfg)
    super().__init__(env, train_cfg, log_dir, device)
    self._wrap_logger_for_training_file()
    self._nudge_gswheel_primary_wheel_actor_bias()

  def _nudge_gswheel_primary_wheel_actor_bias(self) -> None:
    """Break symmetry on fresh GSWheel policies: small antisymmetric bias on primary wheels.

    Left/right opposite signs seed differential-drive exploration (yaw) instead of
    identical forward bias on both wheels. Checkpoints loaded after construction replace
    these weights.
    """
    if self.cfg.get("experiment_name") != "gswheel_velocity":
      return
    actor = getattr(self.alg, "actor", None)
    if actor is None or not hasattr(actor, "mlp"):
      return
    mlp = actor.mlp
    last_lin: nn.Linear | None = None
    for i in range(len(mlp) - 1, -1, -1):
      if isinstance(mlp[i], nn.Linear):
        last_lin = mlp[i]
        break
    if last_lin is None or last_lin.bias is None:
      return
    if last_lin.bias.numel() != 14:
      return
    from mjlab.asset_zoo.robots.gswheel.gswheel_constants import (
      GSWHEEL_ACTOR_PRIMARY_WHEEL_BIAS_INDICES,
      GSWHEEL_ACTOR_PRIMARY_WHEEL_BIAS_LEFT_INIT,
      GSWHEEL_ACTOR_PRIMARY_WHEEL_BIAS_RIGHT_INIT,
    )

    bl = float(GSWHEEL_ACTOR_PRIMARY_WHEEL_BIAS_LEFT_INIT)
    br = float(GSWHEEL_ACTOR_PRIMARY_WHEEL_BIAS_RIGHT_INIT)
    i0, i1 = GSWHEEL_ACTOR_PRIMARY_WHEEL_BIAS_INDICES
    with torch.no_grad():
      last_lin.bias[i0] += bl
      last_lin.bias[i1] += br
    logging.getLogger(__name__).info(
      "GSWheel: primary wheel actor bias init left=%+.3f right=%+.3f (indices %s,%s)",
      bl,
      br,
      i0,
      i1,
    )

  def _wrap_logger_for_training_file(self) -> None:
    """After each rsl_rl log step, append one JSON line to ``training_log.jsonl`` in *log_dir*."""
    logger = self.logger
    orig_log = logger.log

    def log_with_file(*args: object, **kwargs: object) -> None:
      ep_snap = list(logger.ep_extras) if logger.ep_extras else []
      orig_log(*args, **kwargs)
      if logger.disable_logs or not logger.log_dir:
        return
      append_training_iteration_jsonl(
        log_dir=logger.log_dir,
        logger=logger,
        train_cfg=self.cfg,
        it=int(kwargs["it"]),  # type: ignore[arg-type]
        total_it=int(kwargs["total_it"]),  # type: ignore[arg-type]
        start_it=int(kwargs["start_it"]),  # type: ignore[arg-type]
        collect_time=float(kwargs["collect_time"]),  # type: ignore[arg-type]
        learn_time=float(kwargs["learn_time"]),  # type: ignore[arg-type]
        loss_dict=dict(kwargs["loss_dict"]),  # type: ignore[arg-type]
        learning_rate=float(kwargs["learning_rate"]),  # type: ignore[arg-type]
        action_std=kwargs["action_std"],  # type: ignore[arg-type]
        ep_snap=ep_snap,
      )

    logger.log = log_with_file  # type: ignore[method-assign]

  def export_policy_to_onnx(
    self, path: str, filename: str = "policy.onnx", verbose: bool = False
  ) -> None:
    """Export policy to ONNX format using legacy export path.

    Overrides the base implementation to set dynamo=False, avoiding warnings about
    dynamic_axes being deprecated with the new TorchDynamo export path
    (torch>=2.9 default).
    """
    onnx_model = self.alg.get_policy().as_onnx(verbose=verbose)
    onnx_model.to("cpu")
    onnx_model.eval()
    os.makedirs(path, exist_ok=True)
    torch.onnx.export(
      onnx_model,
      onnx_model.get_dummy_inputs(),  # type: ignore[operator]
      os.path.join(path, filename),
      export_params=True,
      opset_version=18,
      verbose=verbose,
      input_names=onnx_model.input_names,  # type: ignore[arg-type]
      output_names=onnx_model.output_names,  # type: ignore[arg-type]
      dynamic_axes={},
      dynamo=False,
    )

  @staticmethod
  def _get_export_paths(checkpoint_path: str) -> tuple[Path, str, Path]:
    """Resolve ONNX export paths from a checkpoint path."""
    export_dir = Path(checkpoint_path).parent
    filename = f"{export_dir.name}.onnx"
    return export_dir, filename, export_dir / filename

  def save(self, path: str, infos=None) -> None:
    """Save checkpoint.

    Extends the base implementation to persist the environment's
    common_step_counter and to respect the ``upload_model`` config flag.
    """
    env_state = {"common_step_counter": self.env.unwrapped.common_step_counter}
    infos = {**(infos or {}), "env_state": env_state}
    # Inline base OnPolicyRunner.save() to conditionally gate W&B upload.
    saved_dict = self.alg.save()
    saved_dict["iter"] = self.current_learning_iteration
    saved_dict["infos"] = infos
    torch.save(saved_dict, path)
    if self.cfg["upload_model"]:
      self.logger.save_model(path, self.current_learning_iteration)

  def load(
    self,
    path: str,
    load_cfg: dict | None = None,
    strict: bool = True,
    map_location: str | None = None,
  ) -> dict:
    """Load checkpoint.

    Extends the base implementation to:
    1. Restore common_step_counter to preserve curricula state.
    2. Migrate legacy checkpoints (actor.* -> mlp.*, actor_obs_normalizer.*
      -> obs_normalizer.*) to the current format (rsl-rl>=4.0).
    """
    loaded_dict = torch.load(path, map_location=map_location, weights_only=False)

    if "model_state_dict" in loaded_dict:
      print(f"Detected legacy checkpoint at {path}. Migrating to new format...")
      model_state_dict = loaded_dict.pop("model_state_dict")
      actor_state_dict = {}
      critic_state_dict = {}

      for key, value in model_state_dict.items():
        # Migrate actor keys.
        if key.startswith("actor."):
          new_key = key.replace("actor.", "mlp.")
          actor_state_dict[new_key] = value
        elif key.startswith("actor_obs_normalizer."):
          new_key = key.replace("actor_obs_normalizer.", "obs_normalizer.")
          actor_state_dict[new_key] = value
        elif key in ["std", "log_std"]:
          actor_state_dict[key] = value

        # Migrate critic keys.
        if key.startswith("critic."):
          new_key = key.replace("critic.", "mlp.")
          critic_state_dict[new_key] = value
        elif key.startswith("critic_obs_normalizer."):
          new_key = key.replace("critic_obs_normalizer.", "obs_normalizer.")
          critic_state_dict[new_key] = value

      loaded_dict["actor_state_dict"] = actor_state_dict
      loaded_dict["critic_state_dict"] = critic_state_dict

    # Migrate rsl-rl 4.x actor keys to 5.x distribution keys.
    actor_sd = loaded_dict.get("actor_state_dict", {})
    if "std" in actor_sd:
      actor_sd["distribution.std_param"] = actor_sd.pop("std")
    if "log_std" in actor_sd:
      actor_sd["distribution.log_std_param"] = actor_sd.pop("log_std")

    load_iteration = self.alg.load(loaded_dict, load_cfg, strict)
    if load_iteration:
      self.current_learning_iteration = loaded_dict["iter"]

    infos = loaded_dict["infos"]
    if infos and "env_state" in infos:
      self.env.unwrapped.common_step_counter = infos["env_state"]["common_step_counter"]
    return infos
