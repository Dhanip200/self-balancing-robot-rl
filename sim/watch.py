"""Watch a trained policy balance the robot in a live MuJoCo viewer window.

Prints the "upright" value (1.0 = perfectly vertical, dot product of the
chassis's up-axis with world-up) twice a second, and automatically resets
and keeps going each time the robot falls, so you can watch several
attempts back to back.

Usage:
    python watch.py
    python watch.py --checkpoint checkpoints/best_model.zip --seconds 60
"""
import argparse
import time

import mujoco
import mujoco.viewer
from stable_baselines3 import PPO
from balance_env import BalanceEnv

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="checkpoints/best_model.zip")
    parser.add_argument("--seconds", type=float, default=40.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    env = BalanceEnv()
    model = PPO.load(args.checkpoint)
    viewer = mujoco.viewer.launch_passive(env.model, env.data)
    print(f"viewer launched, running {args.checkpoint} (seed={args.seed})...", flush=True)

    obs, _ = env.reset(seed=args.seed)
    falls = 0
    last_print = 0.0
    start = time.time()
    while time.time() - start < args.seconds:
        step_start = time.time()
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _info = env.step(action)
        viewer.sync()
        upright = env._upright()
        now = time.time() - start
        if now - last_print > 0.5:
            print(f"t={now:.1f}s  upright={upright:.4f}  (1.0=vertical, <0.9659=strict-cutoff)", flush=True)
            last_print = now
        if terminated:
            falls += 1
            print(f"  >>> FELL at t={now:.1f}s (event #{falls}), upright={upright:.4f} -- resetting", flush=True)
            obs, _ = env.reset(seed=args.seed + falls)
        time.sleep(max(0.0, env.model.opt.timestep - (time.time() - step_start)))

    print(f"\nDone: {falls} falls in {args.seconds:.0f}s. Close the viewer window to exit.", flush=True)
    while viewer.is_running():
        time.sleep(0.1)
