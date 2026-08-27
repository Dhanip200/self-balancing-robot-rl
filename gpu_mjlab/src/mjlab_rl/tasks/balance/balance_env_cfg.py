"""Self-balancing two-wheel-leg robot: mjlab port of the CPU balance_env.py MDP.

Ground truth: Downloads/self-balancing-robot-arduino-model_files/mjcf_assets/
balance_env.py + robot.xml (with the leg-servo forcerange fix). Same obs (11-dim:
imu quat + gyro + wheel vels + leg positions), same 4 actuators, same upright /
gyro-penalty / action-penalty reward, same 15-degree tilt termination, same
+-8-degree pitch + +-1 rad/s angular-velocity-kick reset disturbance.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import torch

from mjlab.actuator.xml_actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import bad_orientation, builtin_sensor, reset_root_state_uniform, time_out
from mjlab.envs.mdp.actions import JointEffortActionCfg, JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.scene import SceneCfg
from mjlab.sim import SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_ROBOT_XML: Path = Path(__file__).parent / "robot.xml"
TILT_LIMIT = math.radians(15)
WHEEL_TORQUE_LIMIT = 0.06
LEG_ANGLE_LIMIT = 0.7854
_ROBOT_CFG = SceneEntityCfg("robot")


def _get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(_ROBOT_XML))


_ROBOT_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    XmlActuatorCfg(target_names_expr=("left_wheel_hinge", "right_wheel_hinge")),
    XmlActuatorCfg(target_names_expr=("left_leg_hinge", "right_leg_hinge")),
  ),
)

_INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.103),
  rot=(1.0, 0.0, 0.0, 0.0),
  joint_pos={
    "left_leg_hinge": 0.0,
    "right_leg_hinge": 0.0,
    "left_wheel_hinge": 0.0,
    "right_wheel_hinge": 0.0,
  },
  joint_vel={".*": 0.0},
)


def _get_robot_cfg() -> EntityCfg:
  return EntityCfg(
    spec_fn=_get_spec,
    articulation=_ROBOT_ARTICULATION,
    init_state=_INIT_STATE,
  )


# Reward: upright - 0.02 * |gyro|^2 - 0.001 * |action_normalized|^2, matching
# balance_env.py exactly. `-projected_gravity_b[:, 2]` is the same "chassis-Z
# dot world-Z" quantity used by bad_orientation below, so reward and
# termination agree on what "upright" means.
def balance_reward(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT_CFG) -> torch.Tensor:
  asset = env.scene[asset_cfg.name]
  upright = -asset.data.projected_gravity_b[:, 2]
  gyro = env.scene["robot/imu_gyro"].data
  action = env.action_manager.action
  return (
    upright
    - 0.02 * torch.sum(gyro * gyro, dim=-1)
    - 0.001 * torch.sum(action * action, dim=-1)
  )


def _make_env_cfg() -> ManagerBasedRlEnvCfg:
  obs_terms = {
    "imu_quat": ObservationTermCfg(func=builtin_sensor, params={"sensor_name": "robot/imu_quat"}),
    "imu_gyro": ObservationTermCfg(func=builtin_sensor, params={"sensor_name": "robot/imu_gyro"}),
    "left_wheel_vel": ObservationTermCfg(func=builtin_sensor, params={"sensor_name": "robot/left_wheel_vel"}),
    "right_wheel_vel": ObservationTermCfg(func=builtin_sensor, params={"sensor_name": "robot/right_wheel_vel"}),
    "left_leg_pos": ObservationTermCfg(func=builtin_sensor, params={"sensor_name": "robot/left_leg_pos"}),
    "right_leg_pos": ObservationTermCfg(func=builtin_sensor, params={"sensor_name": "robot/right_leg_pos"}),
  }

  observations = {
    "actor": ObservationGroupCfg(obs_terms, concatenate_terms=True),
    "critic": ObservationGroupCfg({**obs_terms}, concatenate_terms=True),
  }

  actions: dict[str, ActionTermCfg] = {
    "wheels": JointEffortActionCfg(
      entity_name="robot",
      actuator_names=("left_wheel_hinge", "right_wheel_hinge"),
      scale=WHEEL_TORQUE_LIMIT,
    ),
    "legs": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=("left_leg_hinge", "right_leg_hinge"),
      scale=LEG_ANGLE_LIMIT,
      use_default_offset=False,
    ),
  }

  # +-8deg pitch tilt + +-1 rad/s angular-velocity kick on all 3 axes, same
  # disturbance balance_env.py's reset() uses to force real active recovery.
  events = {
    "reset_base": EventTermCfg(
      func=reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {"pitch": (-math.radians(8), math.radians(8))},
        "velocity_range": {
          "roll": (-1.0, 1.0),
          "pitch": (-1.0, 1.0),
          "yaw": (-1.0, 1.0),
        },
        "asset_cfg": _ROBOT_CFG,
      },
    ),
  }

  rewards = {
    "balance": RewardTermCfg(func=balance_reward, weight=1.0, params={"asset_cfg": _ROBOT_CFG}),
  }

  terminations = {
    "bad_orientation": TerminationTermCfg(
      func=bad_orientation, params={"limit_angle": TILT_LIMIT, "asset_cfg": _ROBOT_CFG}
    ),
    "time_out": TerminationTermCfg(func=time_out, time_out=True),
  }

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"robot": _get_robot_cfg()},
      num_envs=4096,
      env_spacing=1.0,
    ),
    observations=observations,
    actions=actions,
    events=events,
    rewards=rewards,
    terminations=terminations,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="chassis",
      distance=1.5,
      elevation=-20.0,
      azimuth=90.0,
    ),
    sim=SimulationCfg(),
    decimation=1,
    episode_length_s=60.0,
  )


def balance_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = _make_env_cfg()
  if play:
    cfg.episode_length_s = 1e10
    cfg.scene.num_envs = 8
  return cfg


def balance_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(64, 64),
      activation="elu",
      obs_normalization=False,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(64, 64),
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
    experiment_name="self_balance",
    logger="tensorboard",
    save_interval=50,
    num_steps_per_env=24,
    max_iterations=200,
  )
