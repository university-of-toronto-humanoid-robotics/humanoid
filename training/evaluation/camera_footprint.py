"""Project a camera's image bounds onto a horizontal ground plane."""

from __future__ import annotations

import numpy as np


def ground_footprint_corners(
    camera_pos: np.ndarray,
    camera_rot: np.ndarray,
    fovy_deg: float,
    aspect: float,
    ground_z: float,
    max_range_m: float = 8.0,
) -> np.ndarray | None:
  """Return four world-frame ground points, or None if a corner misses the ground."""
  half_height = np.tan(np.deg2rad(fovy_deg) / 2)
  half_width = aspect * half_height
  # MuJoCo cameras look along local -Z; local +X is image right, +Y is up.
  rays_camera = np.array([
    [-half_width, -half_height, -1.0],
    [half_width, -half_height, -1.0],
    [half_width, half_height, -1.0],
    [-half_width, half_height, -1.0],
  ])
  rays_world = rays_camera @ camera_rot.T
  dz = rays_world[:, 2]
  if np.any(dz >= -1e-5) or camera_pos[2] <= ground_z:
    return None
  distance = (ground_z - camera_pos[2]) / dz
  if np.any(distance <= 0) or np.any(distance * np.linalg.norm(rays_world, axis=1) > max_range_m):
    return None
  return camera_pos + distance[:, None] * rays_world
