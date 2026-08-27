from mjlab.tasks.registry import register_mjlab_task

from mjlab_rl.tasks.balance.balance_env_cfg import balance_env_cfg, balance_ppo_runner_cfg

register_mjlab_task(
  task_id="Mjlab-SelfBalance",
  env_cfg=balance_env_cfg(),
  play_env_cfg=balance_env_cfg(play=True),
  rl_cfg=balance_ppo_runner_cfg(),
)
