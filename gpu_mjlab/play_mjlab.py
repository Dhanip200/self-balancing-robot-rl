"""Play the trained self-balance policy across many parallel envs at once,
viewable in a browser via viser (WSL2 forwards localhost automatically).
python play_mjlab.py
"""
import mjlab_rl.tasks.balance  # noqa: F401  (registers "Mjlab-SelfBalance")
from mjlab.scripts.play import PlayConfig, run_play

TASK_ID = "Mjlab-SelfBalance"
CHECKPOINT = "logs/rsl_rl/self_balance/2026-08-26_23-20-56/model_199.pt"

if __name__ == "__main__":
  run_play(
    TASK_ID,
    PlayConfig(
      checkpoint_file=CHECKPOINT,
      num_envs=16,
      viewer="viser",
    ),
  )
