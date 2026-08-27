"""Launch GPU-parallel training for the self-balance task without touching
mjlab's installed site-packages (our task lives in this project instead).
python train_mjlab.py
"""
import mjlab_rl.tasks.balance  # noqa: F401  (registers "Mjlab-SelfBalance")
from mjlab.scripts.train import TrainConfig, launch_training

TASK_ID = "Mjlab-SelfBalance"

if __name__ == "__main__":
  launch_training(task_id=TASK_ID, args=TrainConfig.from_task(TASK_ID))
