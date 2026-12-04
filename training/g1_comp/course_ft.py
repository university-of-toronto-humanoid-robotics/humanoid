"""Competition-course PPO task for the five-map distilled student.

The course is one shared geometry; mjwarp gives each robot its own world.  Route
state and commands are batched tensors, so this does not run the Python viewer
follower once per robot.  Coordinates in the route file remain in CAD metres.
"""

from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
import math

import numpy as np
import torch

from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlModelCfg
from mjlab.sensor.contact_sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul, wrap_to_pi

from evaluation.route import (COURSE_START_XY, CourseMap, build_paths, load_route,
                              CRUISE_SPEED, DOOR_SPEED, RAMP_SPEED, STAIR_SPEED,
                              TEACHER_MIN_VX, TEACHER_MAX_VX, TEACHER_MAX_VY,
                              TEACHER_MAX_YAW, TEACHER_HEADING_GAIN, SPEED_KP,
                              SPEED_FILTER_SECONDS, YAW_RATE_KP, YAW_RATE_FILTER_SECONDS)
from evaluation.student_course import add_student_observations
from .env_cfgs import (g1_course_heightmap_env_cfg, g1_course_heightmap_ppo_runner_cfg,
                       g1_rough_heightmap_env_cfg)
from . import mdp
from .student_actor import TemporalStudentActor


TASK = "Competition-FT"


def _route_data() -> tuple[np.ndarray, ...]:
  route = load_route()
  course = CourseMap.load()
  outbound, _, _ = build_paths(route, course)
  # Spawn only where a standing robot has foot-sized, nearly level support.
  foot_offsets = np.array([[x, y] for x in (-0.13, 0.0, 0.13)
                           for y in (-0.09, 0.0, 0.09)])
  selected = []
  labels = []
  buckets = []
  for p in route["waypoints"]:
    if p["id"] == "P9":  # mid-stair reset leaves one foot inside a riser
      continue
    target = np.array([p["x"], p["y"]])
    index = int(np.linalg.norm(outbound.xy - target, axis=1).argmin())
    candidates = range(max(0, index - 90), min(len(outbound.xy), index + 91), 3)
    valid = []
    for j in candidates:
      xy = outbound.xy[j]
      heights = course.heights_at(xy + foot_offsets)
      if (course.clearance_at(xy) >= 0.32 and
          np.isfinite(heights).all() and np.ptp(heights) <= 0.07):
        valid.append(j)
    if not valid:
      continue
    valid = [j for j in valid if abs(outbound.s[j] - outbound.s[index]) <= 0.35]
    if not valid:
      continue
    for j in np.array(valid)[np.linspace(0, len(valid)-1, min(8, len(valid)), dtype=int)]:
      selected.append((outbound.xy[j, 0], outbound.xy[j, 1],
                       float(course.heights_at(outbound.xy[j])), outbound.s[j]))
      labels.append(p["id"])
      x = outbound.xy[j, 0]
      buckets.append(0 if x >= 9.3 else 1 if x >= 8.5 else 2 if x >= 6.1
                     else 3 if x >= 3.8 else 4 if x >= 2.3 else 5)
  if len(set(labels)) < 12:
    raise ValueError("Too few collision-screened route starts on the CAD course")
  if len(set(buckets)) != 6:
    raise ValueError("Course starts do not cover all six route regions")
  waypoint_s = np.array([outbound.s[np.linalg.norm(outbound.xy - [p["x"], p["y"]],
                                               axis=1).argmin()] for p in route["waypoints"]], np.float32)
  waypoint_xy = np.array([[p["x"], p["y"]] for p in route["waypoints"]], np.float32)
  return (outbound.xy.astype(np.float32), outbound.s.astype(np.float32),
          np.array(selected, np.float32), waypoint_s, waypoint_xy,
          np.array(buckets, np.int64))


_XY, _S, _SPAWNS, _WAYPOINT_S, _WAYPOINT_XY, _BUCKETS = _route_data()


def reset_course_route(env, env_ids: torch.Tensor) -> None:
  """Reset independently to a supported route point, direction, and heading."""
  if len(env_ids) == 0:
    return
  command = env.command_manager.get_term("twist")
  command.advance_curriculum(env_ids)
  n = len(env_ids)
  bucket = torch.randint(command.spawn_group_count.numel(), (n,), device=env.device)
  column = (torch.rand(n, device=env.device) * command.spawn_group_count[bucket]).long()
  selected = command.spawn_groups[bucket, column]
  points = command.spawns[selected]
  reverse = torch.rand(n, device=env.device) < 0.5
  reverse = torch.where(points[:, 3] < 1.0, False, reverse)
  reverse = torch.where(points[:, 3] > float(_S[-1]) - 1.0, True, reverse)
  # Increase heading difficulty along with route length. The final level still
  # covers every orientation, as the evaluation route can begin facing away.
  error_limit = command.heading_limits[command.level[env_ids]]
  error = (torch.rand(n, device=env.device) * 2 - 1) * error_limit
  idx = torch.searchsorted(command.route_s, points[:, 3].contiguous()).clamp(
    1, len(command.route_s) - 2)
  tangent = command.route_xy[idx + 1] - command.route_xy[idx - 1]
  yaw = torch.atan2(tangent[:, 1], tangent[:, 0]) + reverse.float() * math.pi + error

  robot = env.scene["robot"]
  states = robot.data.default_root_state[env_ids].clone()
  origin = env.scene.env_origins[env_ids]
  states[:, :2] += origin[:, :2] + points[:, :2] - command.course_start
  states[:, 2] += origin[:, 2] + points[:, 2]
  zero = torch.zeros_like(yaw)
  states[:, 3:7] = quat_mul(states[:, 3:7], quat_from_euler_xyz(zero, zero, yaw))
  states[:, 7:13] = 0.0
  robot.write_root_state_to_sim(states, env_ids=env_ids)
  command.set_starts(env_ids, points[:, 3], reverse, points[:, :2], yaw, bucket)


@dataclass(kw_only=True)
class CourseRouteCommandCfg(UniformVelocityCommandCfg):
  segment_lengths: tuple[float, ...] = (2.5, 5.0, 8.0, float(_S[-1]))
  arrival_radius: float = 0.25
  short_route_probability: float = 0.20

  def build(self, env):
    return CourseRouteCommand(self, env)


class CourseRouteCommand(UniformVelocityCommand):
  cfg: CourseRouteCommandCfg

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.route_xy = torch.as_tensor(_XY, device=self.device)
    self.route_s = torch.as_tensor(_S, device=self.device)
    self.spawns = torch.as_tensor(_SPAWNS, device=self.device)
    groups = [np.flatnonzero(_BUCKETS == i) for i in range(6)]
    table = np.zeros((6, max(map(len, groups))), dtype=np.int64)
    for i, group in enumerate(groups):
      table[i, :len(group)] = group
    self.spawn_groups = torch.as_tensor(table, device=self.device)
    self.spawn_group_count = torch.as_tensor([len(g) for g in groups], device=self.device)
    self.waypoint_s = torch.as_tensor(_WAYPOINT_S, device=self.device)
    self.waypoint_xy = torch.as_tensor(_WAYPOINT_XY, device=self.device)
    self.segment_lengths = torch.as_tensor(cfg.segment_lengths, device=self.device)
    self.heading_limits = torch.linspace(0.4, math.pi, len(cfg.segment_lengths), device=self.device)
    self.course_start = torch.as_tensor(COURSE_START_XY, device=self.device, dtype=torch.float32)
    self.start_s = torch.zeros(self.num_envs, device=self.device)
    self.progress_s = torch.zeros_like(self.start_s)
    self.reward_s = torch.zeros_like(self.start_s)
    self.goal_s = torch.zeros_like(self.start_s)
    self.next_waypoint = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.delta_s = torch.zeros_like(self.start_s)
    self.reverse = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self.arrived = torch.zeros_like(self.reverse)
    self.cross_track = torch.zeros_like(self.start_s)
    self.spawn_xy = torch.zeros(self.num_envs, 2, device=self.device)
    self.spawn_yaw = torch.zeros_like(self.start_s)
    self.spawn_bucket = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.active_episode = torch.zeros_like(self.reverse)
    self.last_success = torch.zeros_like(self.reverse)
    self.last_bucket = torch.zeros_like(self.spawn_bucket)
    self.last_reverse = torch.zeros_like(self.reverse)
    self.last_valid = torch.zeros_like(self.reverse)
    self.level = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.sampled_level = torch.zeros_like(self.level)
    self.success_streak = torch.zeros_like(self.level)
    self.failure_streak = torch.zeros_like(self.level)
    self.episode_limit_steps = torch.full_like(self.level, 120 * 50)
    self.filtered_vx = torch.zeros_like(self.start_s)
    self.filtered_yaw = torch.zeros_like(self.start_s)
    self.filter_valid = torch.zeros_like(self.reverse)
    self.last_sampled_level = torch.zeros_like(self.level)

  def create_gui(self, name, server, get_env_idx):
    del name, server, get_env_idx  # route commands must remain authoritative

  def advance_curriculum(self, env_ids):
    """Apply the previous episode's result before drawing a new start pose."""
    fell = self._env.termination_manager.get_term("fell_over")[env_ids]
    success = self.arrived[env_ids] & ~fell
    self.last_success[env_ids] = success
    self.last_bucket[env_ids] = self.spawn_bucket[env_ids]
    self.last_reverse[env_ids] = self.reverse[env_ids]
    self.last_valid[env_ids] = self.active_episode[env_ids]
    self.last_sampled_level[env_ids] = self.sampled_level[env_ids]
    # Only the current mastery level changes it. Short rehearsal episodes keep
    # earlier skills in the sample without accelerating promotion.
    eligible = self.active_episode[env_ids] & (self.sampled_level[env_ids] == self.level[env_ids])
    self.success_streak[env_ids] = torch.where(
      eligible & success, self.success_streak[env_ids] + 1, 0)
    self.failure_streak[env_ids] = torch.where(
      eligible & ~success, self.failure_streak[env_ids] + 1, 0)
    promote = self.success_streak[env_ids] >= 2
    demote = self.failure_streak[env_ids] >= 3
    self.level[env_ids] = (self.level[env_ids] + promote.long() - demote.long()).clamp(
      0, len(self.cfg.segment_lengths) - 1)
    self.success_streak[env_ids] = torch.where(promote | demote, 0, self.success_streak[env_ids])
    self.failure_streak[env_ids] = torch.where(promote | demote, 0, self.failure_streak[env_ids])
    short = (torch.rand(len(env_ids), device=self.device) < self.cfg.short_route_probability)
    self.sampled_level[env_ids] = torch.where(short & (self.level[env_ids] > 0),
                                              self.level[env_ids] - 1, self.level[env_ids])

  def set_starts(self, env_ids, start_s, reverse, spawn_xy, yaw, bucket):
    self.start_s[env_ids] = start_s
    self.progress_s[env_ids] = start_s
    self.reward_s[env_ids] = start_s
    length = self.segment_lengths[self.sampled_level[env_ids]]
    reverse_target = (start_s - length).clamp(min=0.0)
    forward_target = (start_s + length).clamp(max=float(_S[-1]))
    reverse_idx = (torch.searchsorted(self.waypoint_s, reverse_target.contiguous(), right=True) - 1).clamp(min=0)
    forward_idx = torch.searchsorted(self.waypoint_s, forward_target.contiguous()).clamp(max=len(_WAYPOINT_S)-1)
    self.goal_s[env_ids] = torch.where(reverse, self.waypoint_s[reverse_idx],
                                      self.waypoint_s[forward_idx])
    next_forward = torch.searchsorted(self.waypoint_s, start_s.contiguous(), right=True)
    next_reverse = torch.searchsorted(self.waypoint_s, start_s.contiguous()) - 1
    self.next_waypoint[env_ids] = torch.where(
      reverse, torch.maximum(next_reverse, reverse_idx),
      torch.minimum(next_forward, forward_idx)).clamp(0, len(_WAYPOINT_S) - 1)
    self.reverse[env_ids] = reverse
    self.arrived[env_ids] = False
    self.delta_s[env_ids] = 0.0
    self.cross_track[env_ids] = 0.0
    self.spawn_xy[env_ids] = spawn_xy
    self.spawn_yaw[env_ids] = yaw
    self.spawn_bucket[env_ids] = bucket
    self.active_episode[env_ids] = True
    actual_length = (self.goal_s[env_ids] - start_s).abs()
    timeout_s = (10.0 + actual_length / TEACHER_MIN_VX * 1.3).clamp(20.0, 120.0)
    self.episode_limit_steps[env_ids] = torch.ceil(timeout_s / self._env.step_dt).long()
    self.filter_valid[env_ids] = False

  def curriculum_state(self):
    state = {name: getattr(self, name).detach().cpu() for name in
             ("level", "sampled_level", "success_streak", "failure_streak")}
    state["segment_lengths"] = self.segment_lengths.detach().cpu()
    return state

  def restore_curriculum(self, state):
    lengths = state.get("segment_lengths")
    if lengths is not None and (lengths.shape != self.segment_lengths.shape or
                                not torch.allclose(lengths, self.segment_lengths.cpu())):
      raise ValueError("Course curriculum resume requires the original segment lengths")
    for name in ("level", "sampled_level", "success_streak", "failure_streak"):
      saved = state[name]
      current = getattr(self, name)
      if saved.shape != current.shape:
        raise ValueError("Course curriculum resume requires the original environment count")
      current.copy_(saved.to(device=self.device))

  def reset(self, env_ids):
    valid = self.last_valid[env_ids]
    success = self.last_success[env_ids]
    bucket = self.last_bucket[env_ids]
    reverse = self.last_reverse[env_ids]
    extras = super().reset(env_ids)
    if valid.any():
      extras["route_success/all"] = success[valid].float().mean().item()
    extras["route_curriculum/mean_level"] = self.level.float().mean().item()
    for i in range(len(self.cfg.segment_lengths)):
      extras[f"route_curriculum/level_{i}_fraction"] = (self.level == i).float().mean().item()
      mask = valid & (self.last_sampled_level[env_ids] == i)
      if mask.any():
        extras[f"route_success/level_{i}"] = success[mask].float().mean().item()
    names = ("door", "obstacles", "ramps", "flat", "stairs", "landing")
    for i, name in enumerate(names):
      for going_back, suffix in ((False, "outbound"), (True, "return")):
        mask = valid & (bucket == i) & (reverse == going_back)
        if mask.any():
          extras[f"route_success/{name}/{suffix}"] = success[mask].float().mean().item()
    return extras

  def _resample_command(self, env_ids):
    self.time_left[env_ids] = 1e8
    self.is_heading_env[env_ids] = False
    self.is_standing_env[env_ids] = False
    self.vel_command_b[env_ids] = 0.0
    self.filter_valid[env_ids] = False

  def _update_command(self):
    pos = self.robot.data.root_link_pos_w[:, :2] - self._env.scene.env_origins[:, :2] + self.course_start
    # Search a local arc-length window: nearby return legs must not jump progress.
    prior_idx = torch.searchsorted(self.route_s, self.progress_s.contiguous()).clamp(0, len(_S) - 1)
    offsets = torch.arange(-55, 56, device=self.device)
    candidates = (prior_idx[:, None] + offsets).clamp(0, len(_S) - 1)
    distances = torch.linalg.vector_norm(self.route_xy[candidates] - pos[:, None, :], dim=-1)
    best = distances.argmin(dim=1)
    idx = candidates.gather(1, best[:, None]).squeeze(1)
    nearest_s = self.route_s[idx]
    self.progress_s = torch.where(self.reverse,
      torch.minimum(self.progress_s, nearest_s), torch.maximum(self.progress_s, nearest_s))
    self.delta_s = torch.where(self.reverse, self.reward_s - nearest_s,
                               nearest_s - self.reward_s).clamp(min=-0.15, max=0.15)
    self.reward_s = nearest_s
    self.cross_track = distances.gather(1, best[:, None]).squeeze(1)
    goal_idx = torch.searchsorted(self.waypoint_s, self.goal_s.contiguous()).clamp(
      max=len(_WAYPOINT_S) - 1)
    target_idx = self.next_waypoint
    reached_target = (torch.linalg.vector_norm(self.waypoint_xy[target_idx] - pos, dim=1)
                      <= self.cfg.arrival_radius)
    self.arrived = reached_target & (target_idx == goal_idx)
    step = torch.where(self.reverse, -1, 1)
    self.next_waypoint = torch.where(reached_target & ~self.arrived,
      (target_idx + step).clamp(0, len(_WAYPOINT_S) - 1), target_idx)
    target_idx = self.next_waypoint
    x = pos[:, 0]
    on_stairs = (x >= 2.3) & (x <= 3.8)
    near_door = (x >= 9.3) & (x <= 10.8)
    on_ramps = (x >= 6.1) & (x <= 8.6)
    lookahead = torch.where(on_stairs | near_door, 0.30, 0.50)
    # Advance by actual waypoint arrival, as the evaluator does. Arc-length
    # progress alone can skip a corner when the robot cuts across a turn.
    target_s = self.waypoint_s[target_idx]
    look_s = torch.where(self.reverse, self.progress_s - lookahead, self.progress_s + lookahead)
    look_s = torch.where(self.reverse, torch.maximum(look_s, target_s),
                         torch.minimum(look_s, target_s)).clamp(0, float(_S[-1]))
    look_idx = torch.searchsorted(self.route_s, look_s.contiguous()).clamp(1, len(_S) - 1)
    prev_s, next_s = self.route_s[look_idx - 1], self.route_s[look_idx]
    mix = ((look_s - prev_s) / (next_s - prev_s).clamp(min=1e-6))[:, None]
    target = self.route_xy[look_idx - 1].lerp(self.route_xy[look_idx], mix)
    angle = wrap_to_pi(torch.atan2(target[:, 1] - pos[:, 1], target[:, 0] - pos[:, 0])
                       - self.robot.data.heading_w)
    speed = torch.where(near_door, DOOR_SPEED,
              torch.where(on_stairs, STAIR_SPEED,
              torch.where(on_ramps, RAMP_SPEED, CRUISE_SPEED)))
    target_distance = torch.linalg.vector_norm(self.waypoint_xy[target_idx] - pos, dim=1)
    speed = torch.maximum(torch.full_like(speed, TEACHER_MIN_VX),
                          speed * (target_distance / 0.40).clamp(0.4, 1.0))
    target_vx = (speed * angle.cos()).clamp(TEACHER_MIN_VX, TEACHER_MAX_VX)
    vy = (speed * angle.sin()).clamp(-TEACHER_MAX_VY, TEACHER_MAX_VY)
    alpha_v = 1 - math.exp(-self._env.step_dt / SPEED_FILTER_SECONDS)
    measured_vx = self.robot.data.root_link_lin_vel_b[:, 0]
    self.filtered_vx = torch.where(self.filter_valid,
      self.filtered_vx + alpha_v * (measured_vx - self.filtered_vx), target_vx)
    vx = (target_vx + SPEED_KP * (target_vx - self.filtered_vx)).clamp(min=TEACHER_MIN_VX)
    vx = torch.minimum(vx, target_vx)
    target_yaw = (TEACHER_HEADING_GAIN * angle).clamp(-TEACHER_MAX_YAW, TEACHER_MAX_YAW)
    alpha_y = 1 - math.exp(-self._env.step_dt / YAW_RATE_FILTER_SECONDS)
    measured_yaw = self.robot.data.root_link_ang_vel_b[:, 2]
    self.filtered_yaw = torch.where(self.filter_valid,
      self.filtered_yaw + alpha_y * (measured_yaw - self.filtered_yaw), target_yaw)
    corrected = (target_yaw + YAW_RATE_KP * (target_yaw - self.filtered_yaw)).clamp(
      -TEACHER_MAX_YAW, TEACHER_MAX_YAW)
    yaw = torch.where((corrected * target_yaw > 0) &
                      (corrected.abs() < target_yaw.abs()), corrected, target_yaw)
    self.filter_valid[:] = True
    self.vel_command_b[:, 0] = torch.where(self.arrived, 0.0, vx)
    self.vel_command_b[:, 1] = torch.where(self.arrived, 0.0, vy)
    self.vel_command_b[:, 2] = torch.where(self.arrived, 0.0, yaw)


def course_horizontal_velocity(env, std: float = 0.5):
  """Track planar velocity; vertical motion is required on the stairs."""
  command = env.command_manager.get_command("twist")
  actual = env.scene["robot"].data.root_link_lin_vel_b[:, :2]
  return torch.exp(-torch.square(command[:, :2] - actual).sum(dim=1) / std**2) - 1.0


def course_angular_velocity(env, std: float = math.sqrt(0.5)):
  """Zero-centred yaw tracking with the inherited roll/pitch rate safeguard."""
  command = env.command_manager.get_command("twist")
  actual = env.scene["robot"].data.root_link_ang_vel_b
  error = torch.square(command[:, 2] - actual[:, 2]) + 0.05 * torch.square(actual[:, :2]).sum(dim=1)
  return torch.exp(-error / std**2) - 1.0


def course_time_cost(env):
  return torch.ones(env.num_envs, device=env.device)


def route_progress_reward(env):
  return env.command_manager.get_term("twist").delta_s / env.step_dt


def route_cross_track_penalty(env):
  return env.command_manager.get_term("twist").cross_track.clamp(max=1.0)


def route_arrived(env):
  return env.command_manager.get_term("twist").arrived


def route_completed_upright(env):
  return route_arrived(env) & ~env.termination_manager.get_term("fell_over")


def course_fall(env):
  return env.termination_manager.get_term("fell_over").float()


def course_segment_timeout(env):
  command = env.command_manager.get_term("twist")
  return env.episode_length_buf >= command.episode_limit_steps


def course_ft_env_cfg(play: bool = False, num_envs: int = 1,
                      segment_lengths: tuple[float, ...] = (2.5, 5.0, 8.0, float(_S[-1]))):
  if not segment_lengths or any(length <= 0 for length in segment_lengths):
    raise ValueError("Course segment lengths must be positive")
  if tuple(sorted(segment_lengths)) != segment_lengths:
    raise ValueError("Course segment lengths must be increasing")
  cfg = add_student_observations(g1_course_heightmap_env_cfg(play=True), "corrupted")
  cfg.scene.num_envs = num_envs
  cfg.sim.njmax = 2048  # CAD course exceeded the inherited 1500 constraint rows.
  cfg.episode_length_s = 120.0
  cfg.events["reset_base"] = EventTermCfg(func=reset_course_route, mode="reset")
  ranges = deepcopy(cfg.commands["twist"].ranges)
  ranges.heading = None
  cfg.commands["twist"] = CourseRouteCommandCfg(
    entity_name="robot", resampling_time_range=(1e8, 1e8),
    heading_command=False, rel_standing_envs=0.0,
    ranges=ranges, segment_lengths=segment_lengths,
  )
  cfg.rewards["track_linear_velocity"] = RewardTermCfg(
    func=course_horizontal_velocity, weight=5.0)
  cfg.rewards["track_angular_velocity"] = RewardTermCfg(
    func=course_angular_velocity, weight=5.0)
  cfg.rewards["time_cost"] = RewardTermCfg(func=course_time_cost, weight=-0.05)
  cfg.rewards["route_progress"] = RewardTermCfg(func=route_progress_reward, weight=5.0)
  cfg.rewards["cross_track"] = RewardTermCfg(func=route_cross_track_penalty, weight=-0.5)
  cfg.rewards["route_arrived"] = RewardTermCfg(func=route_completed_upright, weight=500.0)
  cfg.rewards["is_terminated"] = RewardTermCfg(func=course_fall, weight=-500.0)
  cfg.terminations["route_arrived"] = TerminationTermCfg(func=route_arrived)
  cfg.terminations["route_segment_timeout"] = TerminationTermCfg(
    func=course_segment_timeout, time_out=True)
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (ContactSensorCfg(
    name="course_body_contact",
    primary=ContactMatch(mode="body", pattern=r"^(pelvis|torso_link|.*(shoulder|elbow|wrist).*link)$",
                         entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="terrain"),
    fields=("found", "force"), reduce="maxforce", history_length=4,
  ),)
  cfg.rewards["body_terrain_contact"] = RewardTermCfg(
    func=mdp.wall_contact_penalty, weight=-2.0,
    params={"sensor_name": "course_body_contact", "force_threshold": 10.0})
  # Retain orientation, contacts, slip, effort, smoothness, and fall penalties.
  # The course evaluator deliberately removes randomization; add only the
  # training perturbations that cannot change route geometry.
  if not play:
    rough = g1_rough_heightmap_env_cfg(play=False)
    for name in ("foot_friction", "encoder_bias", "base_com"):
      if name in rough.events:
        cfg.events[name] = deepcopy(rough.events[name])
    cfg.seed = 42
  return cfg


class CourseStudentActor(TemporalStudentActor):
  """Same encoder/MLP weights as BC/DAgger, with PPO exploration attached."""
  def __init__(self, obs, obs_groups, obs_set, output_dim=29, **kwargs):
    kwargs.setdefault("hidden_dims", (512, 256, 256, 128))
    super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)

  def update_normalization(self, obs):
    # Keep the distilled policy's input scale fixed during PPO adaptation.
    if not getattr(self, "freeze_normalization", False):
      super().update_normalization(obs)


def course_ft_runner_cfg():
  cfg = g1_course_heightmap_ppo_runner_cfg()
  cfg.experiment_name = "competition_ft"
  cfg.obs_groups = {"actor": ("student",), "critic": ("critic",)}
  cfg.actor = RslRlModelCfg(
    class_name="g1_comp.course_ft:CourseStudentActor",
    hidden_dims=(512, 256, 256, 128), activation="elu",
    obs_normalization=True,
    distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.10,
                      "std_type": "scalar"},
  )
  cfg.algorithm.class_name = "g1_comp.course_ppo:CoursePPO"
  cfg.algorithm.learning_rate = 3e-5
  cfg.algorithm.entropy_coef = 0.0
  cfg.algorithm.desired_kl = 0.003
  cfg.algorithm.schedule = "fixed"
  cfg.max_iterations = 500
  return cfg
