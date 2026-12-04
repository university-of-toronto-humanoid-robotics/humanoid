"""One PPO batch drawn from the course and five original expert terrains.

Each task keeps its own simulation, command, curriculum, and reward manager.
Only the student observation and 29 joint actions are shared by the policy.
"""

from __future__ import annotations

import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from mjlab.rl import RslRlVecEnvWrapper

from .student_actor import TemporalStudentActor


FEATURES = ("ascend", "descend", "ramps", "obstacles")
EXPERTS = (*FEATURES, "flat")
GROUPS = ("course", *EXPERTS)


def split_env_counts(total: int) -> dict[str, int]:
  """Exactly 50% course and 10% of each original expert terrain."""
  if total < 10 or total % 10:
    raise ValueError("Mixed terrain --num-envs must be a positive multiple of 10")
  unit = total // 10
  return {"course": 5 * unit, **{name: unit for name in EXPERTS}}


class MixedCourseVecEnv(VecEnv):
  """Concatenate fixed task groups into the interface expected by RSL-RL.

  RSL-RL accepts one batch of equal-shaped observations. The separate mjlab
  environments preserve task-specific reward terms and curriculum updates.
  """

  def __init__(self, parts: dict[str, RslRlVecEnvWrapper]):
    if tuple(parts) != GROUPS:
      raise ValueError(f"Expected terrain groups in order {GROUPS}")
    self.parts = parts
    self.unwrapped = parts["course"].unwrapped
    self.cfg = parts["course"].cfg  # logger configuration for the shared policy
    self.device = parts["course"].device
    self.num_envs = sum(part.num_envs for part in parts.values())
    self.num_actions = parts["course"].num_actions
    self.max_episode_length = torch.cat([
      torch.full((part.num_envs,), part.max_episode_length, device=self.device,
                 dtype=torch.long) for part in parts.values()
    ])
    for name, part in parts.items():
      if part.device != self.device or part.num_actions != self.num_actions:
        raise ValueError(f"{name} has a different device or action dimension")
      obs = part.get_observations()
      if obs["student"].shape != (part.num_envs, TemporalStudentActor.OBS_DIM):
        raise ValueError(f"{name} has an incompatible student observation")

  @property
  def episode_length_buf(self) -> torch.Tensor:
    return torch.cat([part.episode_length_buf for part in self.parts.values()])

  @episode_length_buf.setter
  def episode_length_buf(self, value: torch.Tensor) -> None:
    offset = 0
    for part in self.parts.values():
      part.episode_length_buf = value[offset:offset + part.num_envs]
      offset += part.num_envs

  def _observations(self, batches) -> TensorDict:
    return TensorDict({"student": torch.cat([batch["student"] for batch in batches])},
                      batch_size=[self.num_envs])

  def get_observations(self) -> TensorDict:
    return self._observations([part.get_observations() for part in self.parts.values()])

  def reset(self) -> tuple[TensorDict, dict]:
    return self._observations([part.reset()[0] for part in self.parts.values()]), {}

  def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
    observations, rewards, dones, timeouts = [], [], [], []
    log: dict[str, torch.Tensor | float] = {}
    offset = 0
    for name, part in self.parts.items():
      obs, reward, done, extras = part.step(actions[offset:offset + part.num_envs])
      offset += part.num_envs
      observations.append(obs)
      rewards.append(reward)
      dones.append(done)
      timeouts.append(extras.get("time_outs", torch.zeros_like(done, dtype=torch.bool)))
      # Keep reward scales and completion rates visible separately. An aggregate
      # PPO reward obscures regressions on the isolated skills.
      log[f"Mix/{name}/step_reward"] = reward.mean()
      log[f"Mix/{name}/done_rate"] = done.float().mean()
      if name == "flat":
        log["Mix/flat/fall_rate_step"] = (
          part.unwrapped.termination_manager.get_term("fell_over").float().mean())
      else:
        term = "route_arrived" if name == "course" else "rpl_feature_complete"
        log[f"Mix/{name}/success_rate_step"] = (
          part.unwrapped.termination_manager.get_term(term).float().mean())
      for key, value in extras.get("log", {}).items():
        log[f"Mix/{name}/{key}"] = value
    return (self._observations(observations), torch.cat(rewards), torch.cat(dones),
            {"time_outs": torch.cat(timeouts), "log": log})

  def curriculum_state(self) -> dict:
    state = {}
    for name in EXPERTS:
      env = self.parts[name].unwrapped
      state[name] = {"step": env.common_step_counter}
      if name == "flat":
        continue
      terrain = env.scene.terrain
      if terrain is None:
        raise ValueError(f"{name} has no terrain curriculum")
      state[name].update(levels=terrain.terrain_levels.detach().cpu(),
                         types=terrain.terrain_types.detach().cpu())
    return state

  def restore_curriculum(self, state: dict) -> None:
    if set(state) != set(EXPERTS):
      raise ValueError("Mixed PPO checkpoint is missing a terrain curriculum")
    for name in EXPERTS:
      env = self.parts[name].unwrapped
      saved = state[name]
      env.common_step_counter = saved["step"]
      if name == "flat":
        continue
      terrain = env.scene.terrain
      if terrain is None or saved["levels"].numel() != env.num_envs:
        raise ValueError(f"{name} curriculum has an incompatible environment count")
      terrain.terrain_levels[:] = saved["levels"].to(self.device)
      terrain.terrain_types[:] = saved["types"].to(self.device)
      terrain.env_origins[:] = terrain.terrain_origins[
        terrain.terrain_levels, terrain.terrain_types]
      # The next reset should retain the restored level. rpl_feature_progress
      # compares current root x against _lane_start before placing a new robot.
      if getattr(env, "_lane_start", None) is not None:
        env._lane_start[:, 0] = env.scene["robot"].data.root_link_pos_w[:, 0] - 2.8

  def close(self) -> None:
    for part in self.parts.values():
      part.close()
