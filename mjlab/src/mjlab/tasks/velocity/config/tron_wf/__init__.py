from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import tron_wf_flat_env_cfg, tron_wf_rough_env_cfg
from .rl_cfg import tron_wf_ppo_runner_cfg

register_mjlab_task(
  task_id="Mjlab-Velocity-Flat-Tron-Wheelfoot",
  env_cfg=tron_wf_flat_env_cfg(),
  play_env_cfg=tron_wf_flat_env_cfg(play=True),
  rl_cfg=tron_wf_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Velocity-Rough-Tron-Wheelfoot",
  env_cfg=tron_wf_rough_env_cfg(),
  play_env_cfg=tron_wf_rough_env_cfg(play=True),
  rl_cfg=tron_wf_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
