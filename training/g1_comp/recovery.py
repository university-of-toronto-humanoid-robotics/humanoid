"""Flat-ground G1 self-righting task, using Unitree's 29-joint robot."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import MjlabOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from src.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

TASK_ID = "G1-Recovery-Flat"
EPISODE_S = 8.0
HOLD_S = 0.5
# Near the floor with clearance for the home-pose shoulder and elbow shapes.
RESET_HEIGHT = 0.105
STANDING_HEIGHT = 0.68
UPRIGHT_COS = math.cos(math.radians(20))
FOOT_LOAD_N = 15.0
SUCCESS_BONUS = 25.0
FOOT_SENSOR = "feet_ground_contact"


def pelvis_height(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.scene["robot"].data.root_link_pos_w[:, 2:3] - env.scene.env_origins[:, 2:3]


def _vertical_foot_load(env: ManagerBasedRlEnv) -> torch.Tensor:
  force = env.scene[FOOT_SENSOR].data.force
  assert force is not None
  return force[..., 2].abs()


def loaded_feet(env: ManagerBasedRlEnv) -> torch.Tensor:
  return (_vertical_foot_load(env) >= FOOT_LOAD_N).float()


def _pelvis_upright(env: ManagerBasedRlEnv) -> torch.Tensor:
  return -env.scene["robot"].data.projected_gravity_b[:, 2]


def height_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
  height = pelvis_height(env).squeeze(-1)
  return ((height - RESET_HEIGHT) / (0.80 - RESET_HEIGHT)).clamp(0.0, 1.0)


def upright_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
  return _pelvis_upright(env).clamp(0.0, 1.0) * height_reward(env)


class StableStanding:
  """Count consecutive stable control steps independently in each world."""

  def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRlEnv):
    self.hold_steps = math.ceil(HOLD_S / env.step_dt)
    self.consecutive = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    self.torso_id = env.scene["robot"].find_bodies("torso_link")[0][0]

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self.consecutive[slice(None) if env_ids is None else env_ids] = 0

  def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"].data
    torso_quat = robot.body_link_quat_w[:, self.torso_id]
    torso_upright = 1.0 - 2.0 * torso_quat[:, 1:3].square().sum(dim=-1)
    stable = (
      (pelvis_height(env).squeeze(-1) >= STANDING_HEIGHT)
      & (_pelvis_upright(env) >= UPRIGHT_COS)
      & (torso_upright >= UPRIGHT_COS)
      & (robot.root_link_lin_vel_b.norm(dim=-1) <= 0.25)
      & (robot.root_link_ang_vel_b.norm(dim=-1) <= 0.5)
      & (_vertical_foot_load(env) >= FOOT_LOAD_N).all(dim=-1)
    )
    self.consecutive = torch.where(stable, self.consecutive + 1, 0)
    return self.consecutive >= self.hold_steps


def success_bonus(env: ManagerBasedRlEnv) -> torch.Tensor:
  # MJLab multiplies every weighted reward by step_dt. Pay a fixed bonus once.
  return env.termination_manager.get_term("success").float() / env.step_dt


def recovery_timeout(env: ManagerBasedRlEnv) -> torch.Tensor:
  # Success at the time limit is a terminal transition, so PPO should not bootstrap it.
  return mdp.time_out(env) & ~env.termination_manager.get_term("success")


def recovery_env_cfg(*, play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_g1_flat_env_cfg(play=play)
  cfg.episode_length_s = EPISODE_S
  cfg.scene.num_envs = 1 if play else 256
  cfg.commands = {}
  cfg.curriculum = {}
  cfg.metrics = {}
  cfg.scene.sensors = tuple(sensor for sensor in cfg.scene.sensors or () if sensor.name == FOOT_SENSOR)
  cfg.scene.sensors[0].track_air_time = False

  reset_base = cfg.events["reset_base"]
  reset_joints = cfg.events["reset_robot_joints"]
  height_offset = RESET_HEIGHT - cfg.scene.entities["robot"].init_state.pos[2]
  reset_base.params["pose_range"] = {
    "z": (height_offset, height_offset),
    "pitch": (-math.pi / 2, -math.pi / 2),
    "yaw": (-math.pi, math.pi),
  }
  cfg.events = {"reset_base": reset_base, "reset_robot_joints": reset_joints}
  home_terms = cfg.observations["critic"].terms
  terms = {
    name: home_terms[name]
    for name in ("base_lin_vel", "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions")
  }
  terms["pelvis_height"] = ObservationTermCfg(func=pelvis_height)
  terms["loaded_feet"] = ObservationTermCfg(func=loaded_feet)
  cfg.observations = {
    group: ObservationGroupCfg(terms=terms.copy(), concatenate_terms=True, enable_corruption=False)
    for group in ("actor", "critic")
  }

  cfg.rewards = {
    "height": RewardTermCfg(func=height_reward, weight=1.5),
    "upright": RewardTermCfg(func=upright_reward, weight=1.0),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.01),
    "joint_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-2.0),
    "success": RewardTermCfg(func=success_bonus, weight=SUCCESS_BONUS),
  }
  cfg.terminations = {
    "success": TerminationTermCfg(func=StableStanding),
    "time_out": TerminationTermCfg(func=recovery_timeout, time_out=True),
  }
  return cfg


def register_recovery_task() -> None:
  runner_cfg = unitree_g1_ppo_runner_cfg()
  runner_cfg.experiment_name = "g1_recovery_flat"
  runner_cfg.clip_actions = 4.0
  register_mjlab_task(
    task_id=TASK_ID,
    env_cfg=recovery_env_cfg(),
    play_env_cfg=recovery_env_cfg(play=True),
    rl_cfg=runner_cfg,
    runner_cls=MjlabOnPolicyRunner,
  )
