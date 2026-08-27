"""Minimal Gymnasium env for the self-balancing robot MJCF model.

Obs (11): chassis quaternion (4) + gyro (3) + [left_wheel_vel, right_wheel_vel] + [left_leg_pos, right_leg_pos]
Action (4): [left_wheel_torque, right_wheel_torque, left_leg_angle_rad, right_leg_angle_rad],
matching the actuator order in robot.xml's <actuator> block. Leg angles are radians, not
degrees -- MuJoCo's compiler angle="degree" doesn't convert actuator ctrlrange.
Reward: upright bonus - angular velocity penalty - control effort penalty.
Terminates when the chassis tips past ~50 degrees from vertical.
"""
import os
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "robot.xml")
UPRIGHT_LIMIT = np.cos(np.radians(15))  # terminate below this tilt cosine
# was 50 deg: let the policy "solve" the task by toppling over and resting at ~39 deg
# tilt (motionless, not balancing) since that still scored above threshold. 15 deg is
# still lenient (real balancing envs often use ~10-12) but shouldn't be gameable by flopping over.


class BalanceEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, render_mode=None):
        self.model = mujoco.MjModel.from_xml_path(MODEL_PATH)
        self.data = mujoco.MjData(self.model)
        self.chassis_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "chassis")
        self.render_mode = render_mode
        self.viewer = None

        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(11,), dtype=np.float32)
        leg_limit = np.radians(45).astype(np.float32)  # must match ctrlrange in robot.xml (radians, not degrees)
        wheel_limit = np.float32(0.06)  # must match wheel motor ctrlrange in robot.xml
        low = np.array([-wheel_limit, -wheel_limit, -leg_limit, -leg_limit], dtype=np.float32)
        high = np.array([wheel_limit, wheel_limit, leg_limit, leg_limit], dtype=np.float32)
        self.action_space = spaces.Box(low, high, dtype=np.float32)

    def _obs(self):
        quat = self.data.sensor("imu_quat").data
        gyro = self.data.sensor("imu_gyro").data
        wheel_vel = [self.data.sensor("left_wheel_vel").data[0],
                     self.data.sensor("right_wheel_vel").data[0]]
        leg_pos = [self.data.sensor("left_leg_pos").data[0],
                   self.data.sensor("right_leg_pos").data[0]]
        return np.concatenate([quat, gyro, wheel_vel, leg_pos]).astype(np.float32)

    def _upright(self):
        return self.data.xmat[self.chassis_id].reshape(3, 3)[2, 2]  # body-Z . world-Z

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        # Real pitch tilt (about X, the balance-critical axis) up to 8 deg, plus an angular
        # velocity kick -- forces genuine active recovery. The old +-0.02 quaternion nudge was
        # so small the policy could "solve" training by just standing still near equilibrium,
        # never practicing correction from an actual disturbance.
        pitch = self.np_random.uniform(-np.radians(8), np.radians(8))
        half = pitch / 2.0
        self.data.qpos[3:7] = [np.cos(half), np.sin(half), 0, 0]
        self.data.qvel[3:6] = self.np_random.uniform(-1.0, 1.0, size=3)
        mujoco.mj_forward(self.model, self.data)
        return self._obs(), {}

    def step(self, action):
        self.data.ctrl[:] = np.clip(action, self.action_space.low, self.action_space.high)
        mujoco.mj_step(self.model, self.data)

        upright = self._upright()
        gyro = self.data.sensor("imu_gyro").data
        action_normalized = np.asarray(action) / self.action_space.high  # each term now in [-1, 1]
        reward = upright - 0.02 * np.dot(gyro, gyro) - 0.001 * np.dot(action_normalized, action_normalized)
        terminated = bool(upright < UPRIGHT_LIMIT)
        truncated = False
        return self._obs(), float(reward), terminated, truncated, {}

    def render(self):
        if self.viewer is None:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self.viewer.sync()


def demo():
    env = BalanceEnv()
    obs, _ = env.reset(seed=0)
    assert obs.shape == (11,)
    total_r = 0.0
    steps = 0
    for steps in range(1, 201):
        obs, r, term, trunc, _info = env.step(env.action_space.sample() * 0)
        total_r += r
        if term:
            break
    print(f"ran {steps} steps, total_reward={total_r:.3f}, terminated={term}")
    assert np.isfinite(obs).all()
    print("OK: env resets, steps, and returns finite obs/reward.")


if __name__ == "__main__":
    demo()
