"""Show the FPM student's two current 7x7 foothold crops in Viser."""

from __future__ import annotations

import numpy as np
import torch

from g1_comp.student_fpm_actor import foothold_patches
from g1_comp.student_fpm_map import FPM_MAP_WARMUP_S, FpmHeightMap


def current_foothold_patches(actor, observation: torch.Tensor):
  """Return the predictor outputs and exactly the current crops used by the actor."""
  with torch.inference_mode():
    xy = actor.foothold_predictor(observation[:, :actor.STATE_DIM]).reshape(1, 2, 2)
    maps = observation[:, actor.STATE_DIM:actor.STATE_DIM + actor.MAP_DIM]
    maps = maps.reshape(1, 5, 33, 21)
    patches = foothold_patches(maps[:, :1], xy)[0, 0]
  xy = xy[0].cpu().numpy()
  patches = patches.cpu().numpy()
  delta = np.arange(-3, 4)
  rows = np.clip(np.rint((xy[:, 0] + 0.5) / 0.05).astype(int)[:, None] + delta, 0, 32)
  cols = np.clip(np.rint((xy[:, 1] + 0.5) / 0.05).astype(int)[:, None] + delta, 0, 20)
  local = np.stack(np.broadcast_arrays(
    -0.5 + 0.05 * rows[:, :, None],
    -0.5 + 0.05 * cols[:, None, :],
  ), axis=-1)
  return xy, patches, local


class FpmPatchOverlay:
  """Add colored patch samples and predicted landing markers to a student viewer."""

  def setup(self) -> None:
    super().setup()
    self._fpm_colors = ((75, 255, 90), (255, 75, 200))
    self._fpm_points = []
    self._fpm_markers = []
    self._fpm_labels = []
    for index, color in enumerate(self._fpm_colors):
      self._fpm_points.append(self._server.scene.add_point_cloud(
        f"/fpm/current_patch_{index + 1}",
        np.zeros((49, 3), dtype=np.float32), colors=color,
        point_size=0.025, point_shape="circle", visible=False,
      ))
      self._fpm_markers.append(self._server.scene.add_icosphere(
        f"/fpm/predicted_foothold_{index + 1}", radius=0.075,
        color=color, position=(0, 0, 0), visible=False,
      ))
      self._fpm_labels.append(self._server.scene.add_label(
        f"/fpm/label_{index + 1}", f"F{index + 1}",
        position=(0, 0, 0), visible=False,
      ))
    with self._server.gui.add_folder("FPM foothold crops"):
      self._fpm_show = self._server.gui.add_checkbox("Show current 7x7 crops", initial_value=True)
      self._fpm_show_full_map = self._server.gui.add_checkbox(
        "Show full current map (diagnostic)", initial_value=False)
      self._fpm_info = self._server.gui.add_html("Waiting for the first policy observation")
      blank = np.zeros((56, 56, 3), dtype=np.uint8)
      self._fpm_images = [
        self._server.gui.add_image(blank, label=f"F{index + 1}: current 7x7 elevation patch")
        for index in range(2)
      ]

  def sync_env_to_viewer(self) -> None:
    super().sync_env_to_viewer()
    self._map_points.visible = self._fpm_show_full_map.value
    self._self_filter_circle.visible = self._fpm_show_full_map.value
    observation = self.policy.current_observation
    current_map = self.policy.current_map
    full_range = float(np.ptp(current_map)) if current_map is not None else 0.0
    self._map_info.content = (
      f"Full current policy map range: {full_range:.2f} m. "
      "Use the diagnostic checkbox to show all 693 map samples; "
      "the colored dots show only the two foothold crops."
    )
    if observation is None or not self._fpm_show.value:
      for handle in (*self._fpm_points, *self._fpm_markers, *self._fpm_labels):
        handle.visible = False
      return
    xy, patches, local = current_foothold_patches(self.policy.actor, observation)
    low, high = float(patches.min()), float(patches.max())
    map_term = self.env.unwrapped.observation_manager.get_term_cfg("student", "height_scan").func
    source_text = ""
    if isinstance(map_term, FpmHeightMap) and map_term.last_source is not None:
      # The mapper emits lateral-major 21x33 samples; the actor crops 33x21.
      sources = map_term.last_source.reshape(1, 21, 33).transpose(1, 2).float().unsqueeze(1)
      crop_sources = foothold_patches(sources, torch.as_tensor(xy).reshape(1, 2, 2))[0, 0]
      source_text = " ".join(
        f"F{index + 1} source: {100 * (crop_sources[index] == 0).float().mean():.0f}% measured, "
        f"{100 * (crop_sources[index] == 1).float().mean():.0f}% foot fallback, "
        f"{100 * (crop_sources[index] == 2).float().mean():.0f}% inpainted."
        for index in range(2)
      )
    # One color scale for both crops: yellow is higher terrain, blue is lower.
    elevation = (high - patches) / max(high - low, 1e-6)
    colors = np.stack((255 * elevation, 80 + 120 * elevation,
                       255 * (1 - elevation)), axis=-1).astype(np.uint8)
    for index in range(2):
      self._fpm_images[index].image = np.repeat(np.repeat(colors[index], 8, axis=0), 8, axis=1)
    robot = self.env.unwrapped.scene["robot"]
    pelvis_idx = list(robot.body_names).index("pelvis")
    pose = robot.data.body_link_pose_w[0, pelvis_idx].detach().cpu().numpy()
    w, x, y, z = pose[3:7]
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, s], [-s, c]])
    offset = self._scene._scene_offset
    for index in range(2):
      world_xy = local[index].reshape(-1, 2) @ rotation + pose[:2]
      # The policy map stores pelvis height minus terrain height.
      heights = pose[2] - patches[index].reshape(-1) + 0.12
      points = np.column_stack((world_xy, heights)) + offset
      self._fpm_points[index].points = points.astype(np.float32)
      self._fpm_points[index].visible = True
      landing_xy = xy[index] @ rotation + pose[:2]
      landing_z = pose[2] - patches[index, 3, 3] + 0.23
      marker_pos = np.array([*landing_xy, landing_z]) + offset
      self._fpm_markers[index].position = tuple(marker_pos)
      self._fpm_markers[index].visible = True
      self._fpm_labels[index].position = tuple(marker_pos + [0, 0, 0.14])
      self._fpm_labels[index].visible = True
    remaining = max(0.0, FPM_MAP_WARMUP_S -
                    float(self.env.episode_length_buf[0]) * self.env.unwrapped.step_dt)
    warmup_text = f"Map warmup: {remaining:.1f} s remaining. " if remaining > 0 else ""
    self._fpm_info.content = (
      warmup_text +
      f"F1 green: ({xy[0, 0]:+.2f}, {xy[0, 1]:+.2f}) m; "
      f"F2 pink: ({xy[1, 0]:+.2f}, {xy[1, 1]:+.2f}) m in pelvis-yaw coordinates. "
      "Each 49-dot patch is sampled from the current student map. "
      "The policy also samples these two footholds from four earlier maps. "
      "Spheres mark the predicted XY, while patch centers snap to 5 cm cells. "
      f"Heatmaps share a scale: blue is lower, yellow is higher ({low:.2f}–{high:.2f} m below pelvis). "
      + source_text
    )
