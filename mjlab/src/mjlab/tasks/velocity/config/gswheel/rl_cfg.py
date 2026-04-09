"""PPO for Gensong GSWheel aligned with Isaac WF ``WF_TRON1AFlatPPORunnerCfg``.

Algorithm / hyperparameters match
``tron1-rl-isaaclab/.../agents/limx_rsl_rl_ppo_cfg.py`` (WF_TRON1AFlatPPORunnerCfg).

Temporal context: Isaac uses a separate MLP encoder (history len 10 → 3-d latent) in a
custom runner. Stock ``rsl_rl`` + mjlab instead stack the last 10 actor observation
vectors (see ``ObservationGroupCfg.history_length`` in ``env_cfgs``); the policy MLP
input grows accordingly—there is no separate 3-d bottleneck unless we add a custom
``ActorCritic`` module later.
"""

from dataclasses import replace

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


def gswheel_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """RSL-RL PPO: MLP [512,256,128] ELU; rollout/update schedule per WF wheelfoot flat."""
  return RslRlOnPolicyRunnerCfg(
    clip_actions=1.0,
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=False,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 0.6,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=False,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.001,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=5.0e-4,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="gswheel_velocity",
    save_interval=500,
    num_steps_per_env=24,
    max_iterations=10_000,
  )


def gswheel_blind_rough_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Same PPO as flat; logs under ``logs/rsl_rl/gswheel_blind_rough/`` (Isaac ``WFBlindRough``)."""
  return replace(gswheel_ppo_runner_cfg(), experiment_name="gswheel_blind_rough")
