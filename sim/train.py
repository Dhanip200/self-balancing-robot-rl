"""Train a PPO policy from scratch to balance the robot (balance_env.py).

Tracks and saves the best checkpoint by MEAN EPISODE LENGTH (deterministic,
10-seed eval every EVAL_EVERY steps) rather than by reward. Reward-based
selection picks whichever checkpoint has the best cumulative reward, which is
NOT the same as longest survival: a policy that falls in 5 steps with a small
gyro spike can score better total reward than one that wobbles for 40 steps
while genuinely trying to recover from a disturbance. Tracking length instead
avoids that trap and captures the longest-surviving checkpoint continuously,
instead of losing it to a later reward-driven update.

Expect this to take hours on CPU with lots of plateaus (episode length can
sit flat for hundreds of thousands of steps, then jump) -- that's normal for
this task, not a bug. See continue_training.py for squeezing more out of a
checkpoint once a fresh run plateaus for good.

Usage: python train.py
"""
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from balance_env import BalanceEnv

N_ENVS = 8
TOTAL_TIMESTEPS = 8_000_000
EVAL_EVERY = 50_000
EVAL_SEEDS = 10
EVAL_MAX_STEPS = 10_000


def evaluate_length(model, env):
    lens = []
    for seed in range(EVAL_SEEDS):
        obs, _ = env.reset(seed=seed)
        steps = 0
        for _ in range(EVAL_MAX_STEPS):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, _, _ = env.step(action)
            steps += 1
            if term:
                break
        lens.append(steps)
    return float(np.mean(lens))


class BestByLengthCallback(BaseCallback):
    def __init__(self, eval_env, eval_every, save_path):
        super().__init__()
        self.eval_env = eval_env
        self.eval_every = eval_every
        self.save_path = save_path
        self.best_length = -1.0
        self._last_eval_at = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_eval_at >= self.eval_every:
            self._last_eval_at = self.num_timesteps
            length = evaluate_length(self.model, self.eval_env)
            tag = ""
            if length > self.best_length:
                self.best_length = length
                self.model.save(self.save_path)
                tag = "  *** NEW BEST ***"
            print(f"[len-eval] timesteps={self.num_timesteps} mean_ep_len={length:.0f} "
                  f"({length*0.002:.1f}s) best={self.best_length:.0f} ({self.best_length*0.002:.1f}s){tag}", flush=True)
        return True


if __name__ == "__main__":
    train_env = make_vec_env(BalanceEnv, n_envs=N_ENVS)
    eval_env = BalanceEnv()

    model = PPO("MlpPolicy", train_env, verbose=1, tensorboard_log="./tb",
                ent_coef=0.01, target_kl=0.02, device="cpu")

    best_cb = BestByLengthCallback(eval_env, EVAL_EVERY, "./checkpoints/best_by_length")
    checkpoints = CheckpointCallback(save_freq=200_000 // N_ENVS, save_path="./checkpoints/periodic", name_prefix="balance")

    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=[best_cb, checkpoints])
    model.save("./checkpoints/final")
