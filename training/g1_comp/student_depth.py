"""Single-frame 64x64 torso camera for the depth-augmented student."""

from dataclasses import replace
from math import pi

import torch

from mjlab.managers.event_manager import EventTermCfg, requires_model_fields
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

from .camera import head_camera_cfg, head_camera_quat
from .student_distill import student_env_cfg

SENSOR_NAME = "student_depth_camera"
DEPTH_SIZE = 64
MIN_DEPTH_M = 0.2
MAX_DEPTH_M = 5.0
DEPTH_PITCH_DEG = 65.0
EDGE_PIXELS = 5


@requires_model_fields("cam_quat")
def randomize_depth_mount(env, env_ids: torch.Tensor | None) -> None:
  """Episode-wise camera orientation; angles are relative to torso axes."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  count = len(env_ids)
  pitch = (65.0 + 1.5 * torch.randn(count, device=env.device)).clamp(61.0, 69.0)
  roll = (0.75 * torch.randn(count, device=env.device)).clamp(-2.0, 2.0)
  yaw = (0.75 * torch.randn(count, device=env.device)).clamp(-2.0, 2.0)
  offsets = quat_from_euler_xyz(roll * pi / 180, (pitch - 65.0) * pi / 180,
                                yaw * pi / 180)
  nominal = torch.tensor(head_camera_quat(DEPTH_PITCH_DEG), device=env.device,
                         dtype=offsets.dtype).expand(count, -1)
  camera = env.scene[SENSOR_NAME]
  env.sim.model.cam_quat[env_ids, camera.camera_idx] = quat_mul(offsets, nominal)


def depth_observation(env, sensor_name: str = SENSOR_NAME) -> torch.Tensor:
  """Corrupt a clipped depth frame, then flatten to [0, 1]."""
  depth = env.scene[sensor_name].data.depth
  if depth is None or depth.shape[1:] != (DEPTH_SIZE, DEPTH_SIZE, 1):
    raise ValueError(f"Student depth camera must provide [N, {DEPTH_SIZE}, {DEPTH_SIZE}, 1] depth")
  valid = torch.isfinite(depth[..., 0]) & (depth[..., 0] > 0)
  depth = torch.where(valid, depth[..., 0], MAX_DEPTH_M)
  # Gaussian pixel error: 2 cm standard deviation, bounded to +/-4 cm.
  noise = (0.02 * torch.randn_like(depth)).clamp(-0.04, 0.04)
  depth = torch.where(valid, depth + noise, depth)
  depth = depth.clamp(MIN_DEPTH_M, MAX_DEPTH_M) / MAX_DEPTH_M
  dropout = torch.rand_like(depth) < 0.03
  edge = torch.zeros_like(depth, dtype=torch.bool)
  edge[:, :EDGE_PIXELS] = edge[:, -EDGE_PIXELS:] = True
  edge[:, :, :EDGE_PIXELS] = edge[:, :, -EDGE_PIXELS:] = True
  # Replace the baseline 3% with 8% at the outer five pixels.
  dropout = torch.where(edge, torch.rand_like(depth) < 0.08, dropout)
  depth = depth.masked_fill(dropout, 0.0)
  depth = depth.masked_fill((torch.rand(len(depth), device=depth.device) < 0.01)[:, None, None], 0.0)
  return depth.flatten(1)


def student_depth_env_cfg(feature: str, *, stage: str, num_envs: int,
                          resume_levels: list[int] | None = None):
  cfg = student_env_cfg(feature, stage=stage, num_envs=num_envs,
                        resume_levels=resume_levels)
  return attach_student_depth(cfg)


def attach_student_depth(cfg):
  """Give an existing student environment the same camera inputs as training."""
  camera = replace(head_camera_cfg(width=DEPTH_SIZE, height=DEPTH_SIZE, depth_only=True),
                   name=SENSOR_NAME, quat=head_camera_quat(DEPTH_PITCH_DEG))
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (camera,)
  cfg.events["randomize_depth_mount"] = EventTermCfg(func=randomize_depth_mount, mode="reset")
  cfg.observations["student"].terms["depth_image"] = ObservationTermCfg(
    func=depth_observation, params={"sensor_name": SENSOR_NAME},
    delay_min_lag=0, delay_max_lag=1,
  )
  return cfg
