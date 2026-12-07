"""Display the current height-map observation passed to a student policy."""

from __future__ import annotations

import numpy as np
import torch

from mjlab.utils.lab_api.math import quat_apply


SELF_FILTER_RADIUS_M = 0.6
MID360_OFFSET_TORSO = (0.0002835, 0.00003, 0.428434)


class StudentMapPolicy:
  """Capture the policy's current map without changing its action output."""

  def __init__(self, actor):
    self.actor = actor
    self.current_map: np.ndarray | None = None
    self.current_observation: torch.Tensor | None = None

  def __call__(self, obs):
    values = obs["student"]
    start = self.actor.STATE_DIM
    self.current_map = values[0, start:start + 33 * 21].detach().cpu().numpy().copy()
    self.current_observation = values[0:1].detach().clone()
    return self.actor(obs)


class StudentMapOverlay:
  """Viser overlay shared by the terrain player and competition route viewer."""

  map_heading = "Student map"
  map_description = "Current policy map"
  map_color = (30, 210, 255)
  self_filter_color = (255, 160, 40)
  display_lift_m = 0.06

  def setup(self) -> None:
    super().setup()
    along = np.linspace(-0.5, 1.1, 33)
    across = np.linspace(-0.5, 0.5, 21)
    x, y = np.meshgrid(along, across, indexing="ij")
    self._map_xy = np.stack((x.ravel(), y.ravel()), axis=-1)
    initial_colors = np.broadcast_to(
      np.asarray(self.map_color, dtype=np.uint8), (len(self._map_xy), 3)
    ).copy()
    self._map_points = self._server.scene.add_point_cloud(
      "/student_height_map", np.zeros((33 * 21, 3), dtype=np.float32),
      colors=initial_colors, point_size=0.025, point_shape="circle", visible=False,
    )
    self._self_filter_circle = self._server.scene.add_line_segments(
      "/student_self_filter_boundary", np.zeros((64, 2, 3), dtype=np.float32),
      colors=self.self_filter_color, thickness=0.018, visible=False,
    )
    with self._server.gui.add_folder(self.map_heading):
      self._map_info = self._server.gui.add_html("Waiting for the first observation")

  def sync_env_to_viewer(self) -> None:
    super().sync_env_to_viewer()
    values = self.policy.current_map
    if values is None:
      return
    robot = self.env.unwrapped.scene["robot"]
    pelvis_idx = list(robot.body_names).index("pelvis")
    pose = robot.data.body_link_pose_w[0, pelvis_idx].detach().cpu().numpy()
    w, x, y, z = pose[3:7]
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = np.cos(yaw), np.sin(yaw)
    xy = self._map_xy @ np.array([[c, s], [-s, c]]) + pose[:2]
    torso = robot.data.body_link_pose_w[0, list(robot.body_names).index("torso_link")]
    offset = torch.tensor(MID360_OFFSET_TORSO, dtype=torso.dtype, device=torso.device)
    head_xy = (torso[:3] + quat_apply(torso[3:7].unsqueeze(0), offset.unsqueeze(0))[0])[:2]
    within_filter = np.linalg.norm(xy - head_xy.detach().cpu().numpy(), axis=1) < SELF_FILTER_RADIUS_M
    colors = np.broadcast_to(np.asarray(self.map_color, dtype=np.uint8), (len(values), 3)).copy()
    colors[within_filter] = self.self_filter_color
    points = np.column_stack((xy, pose[2] - values + self.display_lift_m))
    self._map_points.points = (points + self._scene._scene_offset).astype(np.float32)
    self._map_points.colors = colors
    self._map_points.visible = True
    if np.any(within_filter):
      angle = np.linspace(0, 2 * np.pi, 65)
      circle_xy = head_xy.detach().cpu().numpy() + SELF_FILTER_RADIUS_M * np.column_stack(
        (np.cos(angle), np.sin(angle))
      )
      ground_z = float(pose[2] - np.median(values[within_filter]) + self.display_lift_m)
      circle = np.column_stack((circle_xy, np.full(len(angle), ground_z)))
      self._self_filter_circle.points = (
        np.stack((circle[:-1], circle[1:]), axis=1) + self._scene._scene_offset
      ).astype(np.float32)
      self._self_filter_circle.visible = True
    self._map_info.content = (
      f"{self.map_description}; height range {np.ptp(values):.2f} m "
      f"(points raised {self.display_lift_m:.2f} m). "
      f"Orange: within {SELF_FILTER_RADIUS_M:.1f} m of LiDAR; "
      "other points: outside. Orange does not imply foot-height fallback."
    )
