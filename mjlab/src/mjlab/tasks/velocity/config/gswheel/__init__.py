from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import gswheel_flat_env_cfg, gswheel_rough_env_cfg
from .rl_cfg import gswheel_blind_rough_ppo_runner_cfg, gswheel_ppo_runner_cfg

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-GSWheel",
  env_cfg=gswheel_flat_env_cfg(),
  play_env_cfg=gswheel_flat_env_cfg(play=True),
  rl_cfg=gswheel_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Isaac wheelfoot ``WFBlindRoughEnvCfg``: blind (no height scan) + ``BLIND_ROUGH_TERRAINS_*``.
register_mjlab_task(
  task_id="Mjlab-Velocity-BlindRough-GSWheel",
  env_cfg=gswheel_rough_env_cfg(),
  play_env_cfg=gswheel_rough_env_cfg(play=True),
  rl_cfg=gswheel_blind_rough_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

# Alias naming (same as ``Mjlab-Velocity-Rough-Tron-Wheelfoot``).
register_mjlab_task(
  task_id="Mjlab-Velocity-Rough-GSWheel",
  env_cfg=gswheel_rough_env_cfg(),
  play_env_cfg=gswheel_rough_env_cfg(play=True),
  rl_cfg=gswheel_blind_rough_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
