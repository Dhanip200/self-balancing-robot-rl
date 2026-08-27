"""Continue training from an existing checkpoint with a reduced learning rate.

Use this once a fresh train.py run plateaus: PPO can get stuck making almost
no progress per rollout once a policy is decent (it keeps hitting target_kl
and early-stopping after 0-1 gradient epochs at the default learning rate).
Dropping the learning rate lets full epochs complete again, often unlocking
another jump in performance. The best-by-length checkpoint only ever updates
on improvement, so a bad continuation run can't destroy a good checkpoint --
worst case you waste some time, you never lose progress.

Usage:
    python continue_training.py --resume-from checkpoints/best_by_length.zip
    python continue_training.py --resume-from checkpoints/best_by_length.zip --min-length 9663
"""
import argparse

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import CheckpointCallback
from balance_env import BalanceEnv
from train import BestByLengthCallback, EVAL_EVERY

N_ENVS = 8

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resume-from", default="checkpoints/best_by_length.zip", help="checkpoint .zip to resume from")
    parser.add_argument("--output", default="checkpoints/continued", help="path (no .zip) to save new best checkpoints to")
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--total-timesteps", type=int, default=8_000_000, help="additional steps to train, on top of the resumed checkpoint's own count")
    parser.add_argument("--min-length", type=float, default=-1.0, help="don't save a new checkpoint unless it beats this mean episode length (steps)")
    args = parser.parse_args()

    train_env = make_vec_env(BalanceEnv, n_envs=N_ENVS)
    eval_env = BalanceEnv()

    model = PPO.load(args.resume_from, env=train_env, learning_rate=args.learning_rate, device="cpu")

    best_cb = BestByLengthCallback(eval_env, EVAL_EVERY, args.output)
    best_cb.best_length = args.min_length
    checkpoints = CheckpointCallback(save_freq=200_000 // N_ENVS, save_path="./checkpoints/periodic_continued", name_prefix="balance")

    model.learn(total_timesteps=args.total_timesteps, callback=[best_cb, checkpoints], reset_num_timesteps=False)
    model.save(f"{args.output}_final")
