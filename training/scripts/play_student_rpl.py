"""Play a BC or DAgger student checkpoint on one expert terrain."""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import replace
from pathlib import Path

import _setup  # noqa: F401  (registers the RPL tasks)
import numpy as np
import torch

from evaluation.camera_footprint import ground_footprint_corners
from evaluation.fpm_patch_viewer import FpmPatchOverlay
from evaluation.student_course import add_student_observations
from evaluation.student_map_viewer import StudentMapOverlay, StudentMapPolicy
from g1_comp.camera import CAMERA_PITCH, head_camera_cfg, set_head_camera_pitch
from g1_comp.env_cfgs import g1_flat_heightmap_env_cfg
from g1_comp.rpl import rpl_env_cfg, rpl_maze_env_cfg
from g1_comp.student_actor import LegacyTemporalStudentActor, TemporalStudentActor
from g1_comp.student_fpm_actor import FpmStudentActor
from g1_comp.student_fpm_map import FPM_MAP_WARMUP_S, attach_fpm_observations
from g1_comp.student_depth import DEPTH_PITCH_DEG, SENSOR_NAME, attach_student_depth
from g1_comp.student_depth_actor import DepthStudentActor
from g1_comp.student_mapping.observation import StudentMapCfg
from g1_comp.student_distill import FEATURES_V2, TASKS
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer
from mjlab.viewer.base import ViewerAction


class StudentMapViserViewer(StudentMapOverlay, ViserPlayViewer):
  """Show the student input map alongside a single RPL terrain."""

  def setup(self) -> None:
    super().setup()
    sensors = self.env.unwrapped.scene.sensors
    self._head_camera = sensors.get(SENSOR_NAME) or sensors.get("head_camera")
    self._camera_footprint = None
    if self._head_camera is not None:
      self._camera_footprint = self._server.scene.add_line_segments(
        "/head_camera_ground_footprint", np.zeros((4, 2, 3), dtype=np.float32),
        colors=(40, 255, 80), thickness=0.025, visible=False,
      )
      with self._server.gui.add_folder("Head camera mount"):
        self._server.gui.add_html(
          "64×64 depth only, centred square crop (42° × 42° view). "
          "Pitch adjusts the camera mount, not a head joint. "
          "The green outline shows its ground footprint."
        )
        pitch = self._server.gui.add_slider(
          "Camera pitch (degrees down)", min=0.0, max=85.0, step=1.0,
          initial_value=float(np.clip(
            DEPTH_PITCH_DEG if self._head_camera.cfg.name == SENSOR_NAME else CAMERA_PITCH,
            0, 85,
          )),
        )

        @pitch.on_update
        def _(event) -> None:
          self.request_action("CUSTOM", ("camera_pitch", float(event.target.value)))

    # Populate the camera and robot meshes at the reset pose even when paused.
    sim = self.env.unwrapped.sim
    sim.forward()
    sim.sense()
    self._scene.update(sim.data)
    self._camera_overlays.update(sim.data, self._scene.env_idx, self._scene._scene_offset)
    self._server.flush()

  def _handle_custom_action(self, action, payload) -> bool:
    if action == ViewerAction.CUSTOM and isinstance(payload, tuple) and payload[0] == "camera_pitch":
      set_head_camera_pitch(self.env.unwrapped.sim, self._head_camera, payload[1])
      self._scene.needs_update = True
      return True
    return super()._handle_custom_action(action, payload)

  def sync_env_to_viewer(self) -> None:
    super().sync_env_to_viewer()
    if self._camera_footprint is None:
      return
    values = self.policy.current_map
    if values is None:
      return
    sim = self.env.unwrapped.sim
    index = self._head_camera.camera_idx
    pos = sim.data.cam_xpos[0, index].cpu().numpy()
    rot = sim.data.cam_xmat[0, index].cpu().numpy().reshape(3, 3)
    robot = self.env.unwrapped.scene["robot"]
    pelvis_z = float(robot.data.root_link_pos_w[0, 2])
    ground_z = pelvis_z - float(np.median(values))
    corners = ground_footprint_corners(
      pos, rot, float(sim.mj_model.cam_fovy[index]),
      self._head_camera.cfg.width / self._head_camera.cfg.height, ground_z,
    )
    if corners is None:
      self._camera_footprint.visible = False
      return
    corners[:, 2] = ground_z + 0.07
    corners += self._scene._scene_offset
    self._camera_footprint.points = np.stack(
      (corners, np.roll(corners, -1, axis=0)), axis=1
    ).astype(np.float32)
    self._camera_footprint.visible = True


class FpmStudentMapViserViewer(FpmPatchOverlay, StudentMapViserViewer):
  """Add the FPM actor's two predicted foothold crops to the map view."""


class FpmWarmupVecEnv(RslRlVecEnvWrapper):
  """Keep FPM playback commands at zero while its five-map history fills."""

  def get_observations(self):
    twist = self.unwrapped.command_manager.get_term("twist")
    warmup_steps = math.ceil(FPM_MAP_WARMUP_S / self.unwrapped.step_dt)
    holding = self.episode_length_buf < warmup_steps
    if holding.any():
      twist.time_left[holding] = 1e9
      twist.is_heading_env[holding] = False
      twist.is_standing_env[holding] = True
      twist.vel_command_b[holding] = 0
    releasing = self.episode_length_buf == warmup_steps
    if releasing.any():
      twist.is_standing_env[releasing] = False
      twist.time_left[releasing] = 0  # resample after this control step
    return super().get_observations()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("feature", choices=FEATURES_V2)
  parser.add_argument("--checkpoint", type=Path, required=True,
                      help="BC, DAgger, or Competition-FT exported student_*.pt checkpoint")
  parser.add_argument("--terrain-level", type=int, choices=range(10), default=9)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--map-mode", choices=("clean", "corrupted"), default="corrupted")
  parser.add_argument("--observation-delay-s", type=float, default=None,
                      help="Override the checkpoint's map delay; use 0 for an immediate map")
  parser.add_argument("--viewer", choices=("viser", "native", "none"), default="viser")
  parser.add_argument("--stand-still", action="store_true",
                      help="Keep the velocity and yaw command at zero while the policy balances")
  parser.add_argument("--start-paused", action="store_true",
                      help="Start Viser with the robot stationary; Play resumes zero-command balancing")
  parser.add_argument("--head-camera", action="store_true",
                      help="Render a centred 64x64 single-channel depth view in Viser")
  parser.add_argument("--steps", type=int, default=250, help="Steps with --viewer none")
  args = parser.parse_args()
  if not args.checkpoint.is_file():
    parser.error(f"Student checkpoint not found: {args.checkpoint}")
  if args.steps < 1:
    parser.error("--steps must be positive")
  if args.observation_delay_s is not None and args.observation_delay_s < 0:
    parser.error("--observation-delay-s must be nonnegative")
  if args.start_paused and args.viewer != "viser":
    parser.error("--start-paused requires --viewer viser")

  saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
  if saved.get("stage") not in ("bc", "dagger", "course-ppo") or "student" not in saved:
    raise ValueError("Expected a BC, DAgger, or Competition-FT student_*.pt checkpoint")
  obs_dim = saved.get("observation_dim", LegacyTemporalStudentActor.OBS_DIM)
  if saved.get("student_kind") == "foothold-patches-v1":
    if obs_dim != FpmStudentActor.OBS_DIM:
      raise ValueError("Foothold checkpoint has an unexpected observation size")
    actor_cls = FpmStudentActor
    map_cfg = StudentMapCfg(**saved["map_config"])
    history_length = 5
  elif obs_dim == LegacyTemporalStudentActor.OBS_DIM:
    actor_cls = LegacyTemporalStudentActor
    map_cfg = StudentMapCfg(**saved["map_config"]) if "map_config" in saved else StudentMapCfg()
    history_length = 2
  elif obs_dim == TemporalStudentActor.OBS_DIM:
    actor_cls = TemporalStudentActor
    map_cfg = StudentMapCfg(**saved["map_config"]) if "map_config" in saved else StudentMapCfg()
    history_length = 5
  elif obs_dim == DepthStudentActor.OBS_DIM:
    actor_cls = DepthStudentActor
    map_cfg = StudentMapCfg(**saved["map_config"]) if "map_config" in saved else StudentMapCfg()
    history_length = 5
  else:
    raise ValueError(f"Unsupported student observation size: {obs_dim}")
  if args.observation_delay_s is not None:
    map_cfg = replace(map_cfg, observation_delay_s=args.observation_delay_s)

  os.environ["G1_PLAY_TERRAIN_LEVEL"] = str(args.terrain_level)
  os.environ["G1_PLAY_TERRAIN_SEED"] = str(args.seed)
  torch.manual_seed(args.seed)
  terrain_cfg = (g1_flat_heightmap_env_cfg(play=True) if args.feature == "flat" else
                 rpl_maze_env_cfg(play=True) if args.feature == "maze" else
                 rpl_env_cfg(args.feature, play=True))
  cfg = add_student_observations(terrain_cfg, args.map_mode,
                                 history_length=history_length, map_cfg=map_cfg)
  if actor_cls is FpmStudentActor:
    cfg = attach_fpm_observations(cfg, args.map_mode)
  if actor_cls is DepthStudentActor:
    cfg = attach_student_depth(cfg)
  if args.stand_still:
    cfg.commands["twist"].rel_standing_envs = 1.0
  if args.head_camera and actor_cls is not DepthStudentActor:
    # Keep the original vertical field of view. A 1:1 aspect is the centred
    # square crop of the 16:9 view, rendered directly as one depth channel.
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (
      head_camera_cfg(width=64, height=64, depth_only=True),
    )
  if args.viewer == "viser":
    # The ordinary terrain_scan debug dots are ground truth, even when the
    # student's actual input comes from the corrupted map.
    for sensor in cfg.scene.sensors or ():
      if sensor.name == "terrain_scan":
        sensor.debug_vis = False
  cfg.scene.num_envs = 1
  cfg.seed = args.seed
  agent_cfg = load_rl_cfg(TASKS[args.feature])
  wrapper_cls = (FpmWarmupVecEnv if actor_cls is FpmStudentActor and not args.stand_still
                 else RslRlVecEnvWrapper)
  env = wrapper_cls(ManagerBasedRlEnv(cfg=cfg, device="cpu"),
                    clip_actions=agent_cfg.clip_actions)
  try:
    obs = env.get_observations()
    policy = actor_cls(obs, {"student": ["student"]}, "student").to("cpu")
    policy.load_state_dict(saved["student"], strict=True)
    policy.eval()
    level_info = "" if args.feature == "flat" else f" level {args.terrain_level},"
    print(f"Playing {args.feature}{level_info} seed {args.seed}, "
          f"{args.map_mode} map (delay {map_cfg.observation_delay_s:g}s), "
          f"checkpoint {args.checkpoint}"
          f"{' with zero velocity command' if args.stand_still else ''}"
          f"{' and 64x64 depth camera' if args.head_camera or actor_cls is DepthStudentActor else ''}", flush=True)
    if args.viewer == "viser":
      viewer_cls = FpmStudentMapViserViewer if actor_cls is FpmStudentActor else StudentMapViserViewer
      viewer = viewer_cls(env, StudentMapPolicy(policy))
      if args.map_mode == "clean":
        viewer.map_heading = "Ground truth elevation map"
        viewer.map_description = "Exact terrain heights, including the 0.6 m circle"
      if args.start_paused:
        with torch.inference_mode():
          viewer.policy(env.get_observations())
        viewer.pause()
      viewer.run()
    elif args.viewer == "native":
      NativeMujocoViewer(env, policy).run()
    else:
      with torch.inference_mode():
        for _ in range(args.steps):
          if actor_cls is FpmStudentActor:
            obs = env.get_observations()
          obs, _, _, _ = env.step(policy(obs))
      print(f"Completed {args.steps} steps", flush=True)
  finally:
    env.close()


if __name__ == "__main__":
  main()
