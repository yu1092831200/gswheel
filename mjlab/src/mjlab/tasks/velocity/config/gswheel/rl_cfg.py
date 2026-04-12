"""PPO for GSWheel aligned with Isaac WF ``WF_TRON1AFlatPPORunnerCfg`` (scalars + policy layout).

Scalar schedule matches
``tron1-rl-isaaclab/.../agents/limx_rsl_rl_ppo_cfg.py`` (``WF_TRON1AFlatPPORunnerCfg``).

**Policy / observations**: the env exposes ``actor_state`` (current frame) and
``actor_hist`` (10× flattened same vector). The actor is
:class:`~mjlab.rl.models.HistoryEncoderMlpActor`: MLP ``[256, 128]`` on history →
3-D latent, concatenated with ``actor_state``, then the usual ``[512, 256, 128]``
Gaussian head (same widths as Isaac's actor MLP after the encoder).

Differences from LimX Isaac code remain (simulator, no auxiliary encoder–critic
matching loss, ``encoder_output_detach=False`` so PPO trains the encoder
end-to-end unless you change it).

PPO uses slightly higher entropy / learning rate / ``desired_kl`` than the
earlier GSWheel defaults to limit premature collapse of ``policy_mean_std``.

Experiment dirs: ``gswheel_velocity`` / ``gswheel_blind_rough``.
"""

from dataclasses import replace

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


def gswheel_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """RSL-RL PPO with Isaac WF–style history encoder + MLP policy."""
  return RslRlOnPolicyRunnerCfg(
    clip_actions=1.0,
    obs_groups={
      "actor": ("actor_state", "actor_hist"),
      "critic": ("critic",),
    },
    actor=RslRlModelCfg(
      class_name="mjlab.rl.models.history_encoder_mlp_actor.HistoryEncoderMlpActor",
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      history_encoder_hidden_dims=(256, 128),
      encoder_out_dim=3,
      encoder_output_detach=False,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      # Stronger entropy + slightly looser KL so the policy keeps exploring while
      # optimizing twist tracking (previous runs drove ``policy_mean_std`` very low).
      entropy_coef=0.004,
      num_learning_epochs=6,
      num_mini_batches=4,
      learning_rate=5.0e-4,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.015,
      max_grad_norm=1.0,
      normalize_advantage_per_mini_batch=False,
    ),
    experiment_name="gswheel_velocity",
    save_interval=500,
    num_steps_per_env=24,
    max_iterations=10_000,
  )


def gswheel_blind_rough_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Same PPO as flat; different ``experiment_name`` for rough logs."""
  return replace(gswheel_ppo_runner_cfg(), experiment_name="gswheel_blind_rough")
