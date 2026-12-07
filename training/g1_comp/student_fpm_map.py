"""Five noisy scans plus the relative poses needed to crop one world foothold."""

from __future__ import annotations

import torch

from .student_mapping.observation import StudentHeightMap


FPM_MAP_WARMUP_S = 1.4  # Five 3 Hz scans need ~1.36 s on the 20 ms control clock.


class FpmHeightMap(StudentHeightMap):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.pose_history = torch.zeros((self.n, 5, 3), device=self.device)

  def reset(self, env_ids=None):
    super().reset(env_ids)
    self.pose_history[slice(None) if env_ids is None else env_ids] = 0

  def __call__(self, env, sensor_name, map_cfg, return_history=True, history_length=5):
    was_fresh = self.fresh.clone()
    last_map_time = self.last_map_time.clone()
    scans = super().__call__(env, sensor_name, map_cfg, return_history, history_length)
    if not return_history or history_length != 5:
      raise ValueError("Foothold student requires five historical maps")
    robot = env.scene["robot"]
    pelvis = robot.data.body_link_pose_w[:, list(robot.body_names).index("pelvis")]
    q = pelvis[:, 3:]
    yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]),
                      1 - 2 * (q[:, 2].square() + q[:, 3].square()))
    pose = torch.cat((pelvis[:, :2], yaw[:, None]), dim=1)
    updated = self.last_map_time != last_map_time
    if updated.any():
      prior = self.pose_history[updated, :-1].clone()
      self.pose_history[updated, 1:] = prior
      self.pose_history[updated, 0] = pose[updated]
      initial = updated & was_fresh
      self.pose_history[initial] = pose[initial, None, :].expand(-1, 5, -1)
    # The first scan is resampled at the current pelvis pose each control step.
    poses = torch.cat((pose[:, None, :], self.pose_history[:, 1:]), dim=1)
    delta = poses[..., :2] - pose[:, None, :2]
    c, s = yaw.cos()[:, None], yaw.sin()[:, None]
    along = c * delta[..., 0] + s * delta[..., 1]
    across = -s * delta[..., 0] + c * delta[..., 1]
    relative = torch.stack((along, across, poses[..., 2] - yaw[:, None]), dim=-1)
    return torch.cat((scans, relative.reshape(self.n, -1)), dim=1)


def clean_fpm_scan(env, sensor_name, history_length=5):
  from evaluation.student_course import clean_student_height_scan
  scans = clean_student_height_scan(env, sensor_name, history_length)
  return torch.cat((scans, scans.new_zeros((len(scans), 15))), dim=1)


def attach_fpm_observations(cfg, map_mode):
  term = cfg.observations["student"].terms["height_scan"]
  if map_mode == "clean":
    term.func = clean_fpm_scan
  elif map_mode == "corrupted":
    term.func = FpmHeightMap
  else:
    raise ValueError("Foothold student supports clean or corrupted maps")
  # Height values are already clamped by the mapper; relative poses must not be.
  term.clip = None
  return cfg
