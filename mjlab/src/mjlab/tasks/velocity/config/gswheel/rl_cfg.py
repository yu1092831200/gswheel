"""PPO for Gensong GSWheel aligned with Isaac WF ``WF_TRON1AFlatPPORunnerCfg``.

Numeric PPO / policy settings mirror
``tron1-rl-isaaclab/.../agents/limx_rsl_rl_ppo_cfg.py`` → ``WF_TRON1AFlatPPORunnerCfg``:
``num_steps_per_env=24``, ``max_iterations=10000``, ``save_interval=500``,
``init_noise_std=1.0`` (here ``GaussianDistribution`` ``init_std``), hidden
``[512, 256, 128]`` + ELU, ``entropy_coef=0.01``, ``learning_rate=1e-3``,
``schedule="adaptive"``, and the same ``clip_param`` / GAE / value-loss flags as Isaac.

Temporal context: Isaac wires ``obs_history_len=10`` into a separate MLP encoder
(10-step history → 3-d latent). Stock ``rsl_rl`` + mjlab stacks the last 10 actor
observation vectors instead (``ObservationGroupCfg.history_length`` in ``env_cfgs``), so
the policy MLP input is wider and there is no 3-d bottleneck unless a custom
``ActorCritic`` is added later.

Log directory names stay ``gswheel_velocity`` / ``gswheel_blind_rough`` so existing
mjlab tooling (e.g. GSWheel actor bias init in the runner) keeps matching; Isaac uses
``wf_tron_1a_flat`` / ``wf_tron_1a_blind_rough`` for the same hyperparameter recipe.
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
        "init_std": 1.0,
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
      entropy_coef=0.01,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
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
