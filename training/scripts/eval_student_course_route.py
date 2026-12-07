"""Run a distilled student checkpoint on the competition route.

From training/:
  python scripts/eval_student_course_route.py --checkpoint path/to/student_1000.pt --map-mode corrupted
  python scripts/eval_student_course_route.py --checkpoint models/RPL/student/depth/student_2000.pt --map-mode corrupted
  mjpython scripts/eval_student_course_route.py --checkpoint path/to/student_1000.pt --map-mode clean --viewer native

A checkpoint whose observation size is 7,775 is the depth student. That run
attaches the same 64x64 torso depth camera used in training and shows it in
Viser under Camera Feeds. The green ground footprint follows that camera.
"""

from __future__ import annotations

import argparse
import math
from datetime import datetime
from pathlib import Path

import _setup  # noqa: F401  (registers the course task)
import torch

from evaluation.route import (ROUTE, CourseMap, build_paths, build_waypoint_paths,
                              load_route, start_before_waypoint, without_waypoint)
from evaluation.student_course import student_course_env_cfg
from evaluation.fpm_patch_viewer import FpmPatchOverlay
from evaluation.student_map_viewer import StudentMapOverlay, StudentMapPolicy
from g1_comp.camera import head_camera_cfg
from g1_comp.student_actor import LegacyTemporalStudentActor, TemporalStudentActor
from g1_comp.student_fpm_actor import FpmStudentActor
from g1_comp.student_fpm_map import FPM_MAP_WARMUP_S, attach_fpm_observations
from g1_comp.student_depth import DEPTH_PITCH_DEG, attach_student_depth
from g1_comp.student_depth_actor import DepthStudentActor
from g1_comp.student_mapping.observation import StudentMapCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg

from eval_course_route import (NativeRouteViewer, RouteEvaluation, RouteViewer, TASK,
                               TRAINING, configure_course_spawn)


class StudentRouteViewer(StudentMapOverlay, RouteViewer):
  """Overlay the student's actual input map on the competition route."""

  map_color = (255, 80, 220)  # distinguish it from the cyan outbound route

  def setup(self) -> None:
    super().setup()
    # A paused viewer does not submit scene updates. Render the reset pose,
    # including the depth camera, so it aligns with the route and height-map dots.
    sim = self.env.unwrapped.sim
    sim.forward()
    sim.sense()
    self._scene.update(sim.data)
    self._camera_overlays.update(sim.data, self._scene.env_idx, self._scene._scene_offset)
    self._server.flush()


class FpmStudentRouteViewer(FpmPatchOverlay, StudentRouteViewer):
  """Show the FPM student's predicted footholds and current map crops."""


class FpmWarmupRouteEvaluation(RouteEvaluation):
  """Hold the route command at zero until five FPM scans have accumulated."""

  def start_trial(self) -> None:
    super().start_trial()
    self._map_warmup_steps = math.ceil(FPM_MAP_WARMUP_S / self.base.step_dt)

  def step(self) -> None:
    if self.status != "running":
      return
    if self.step_count >= self._map_warmup_steps:
      super().step()
      return
    # Advance physics and the map, but do not advance the route follower.
    self._write_command(0, 0, 0)
    with torch.inference_mode():
      obs = self.env.get_observations()
      action = self.policy(obs)
      _, _, dones, _ = self.env.step(action)
    self.step_count += 1
    if bool(dones[0].item()):
      self.finish("fall" if bool(self.base.reset_terminated[0].item()) else "env_timeout")
    elif self.step_count * self.base.step_dt >= self.max_seconds:
      self.finish("timeout")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--checkpoint", type=Path, required=True,
                      help="BC, DAgger, or Competition-FT exported student_*.pt checkpoint")
  parser.add_argument("--map-mode", choices=("clean", "corrupted", "corrupted-mid-leg-cap"),
                      default="corrupted")
  parser.add_argument("--route", type=Path, default=ROUTE)
  parser.add_argument("--skip-a1", action="store_true",
                      help="Remove A1 from the route and go directly from P4 to A2")
  parser.add_argument("--start-waypoint", help="Start before an outbound route waypoint, e.g. P8")
  parser.add_argument("--start-direction", choices=("outbound", "return"), default="outbound")
  parser.add_argument("--start-lead-m", type=float, default=0.5,
                      help="Distance before the chosen waypoint; 0 starts at it (default: 0.5)")
  parser.add_argument("--face-waypoint",
                      help="Aim the spawn at this waypoint instead of along the route")
  parser.add_argument("--viewer", choices=("viser", "native", "none"), default="viser")
  parser.add_argument("--head-camera", action="store_true",
                      help="Show RGB and depth from the simulated head camera in Viser")
  parser.add_argument("--start-paused", action="store_true",
                      help="Open Viser without advancing physics or the route controller")
  parser.add_argument("--max-seconds", type=float, default=300.0)
  parser.add_argument("--stop-after-m", type=float,
                      help="Finish a benchmark trial after this much route progress")
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--output", type=Path)
  parser.add_argument("--no-log", action="store_true")
  parser.add_argument("--simplified", action="store_true",
                      help="Walk each waypoint straight, then turn in place. "
                           "Never command forward speed and yaw at the same time.")
  args = parser.parse_args()
  if not args.checkpoint.is_file():
    parser.error(f"Student checkpoint not found: {args.checkpoint}")
  if args.max_seconds <= 0:
    parser.error("--max-seconds must be positive")
  if args.stop_after_m is not None and args.stop_after_m <= 0:
    parser.error("--stop-after-m must be positive")
  if args.face_waypoint and not args.start_waypoint:
    parser.error("--face-waypoint requires --start-waypoint")
  if args.start_direction == "return" and not args.start_waypoint:
    parser.error("--start-direction return requires --start-waypoint")
  saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
  if saved.get("stage") not in ("bc", "dagger", "course-ppo") or "student" not in saved:
    raise ValueError("Expected a BC, DAgger, or Competition-FT student_*.pt checkpoint")
  # Checkpoints saved before observation_dim are the two-map CNN.
  obs_dim = saved.get("observation_dim", LegacyTemporalStudentActor.OBS_DIM)
  if saved.get("student_kind") == "foothold-patches-v1":
    if obs_dim != FpmStudentActor.OBS_DIM:
      raise ValueError("Foothold checkpoint has an unexpected observation size")
    actor_cls = FpmStudentActor
    history_length = 5
  elif obs_dim == LegacyTemporalStudentActor.OBS_DIM:
    actor_cls = LegacyTemporalStudentActor
    history_length = 2
  elif obs_dim == TemporalStudentActor.OBS_DIM:
    actor_cls = TemporalStudentActor
    history_length = 5
  elif obs_dim == DepthStudentActor.OBS_DIM:
    actor_cls = DepthStudentActor
    history_length = 5
  else:
    raise ValueError(f"Unsupported student observation size: {obs_dim}")
  map_cfg = StudentMapCfg(**saved["map_config"]) if "map_config" in saved else None

  route = load_route(args.route)
  if args.skip_a1:
    if args.start_waypoint == "A1" or args.face_waypoint == "A1":
      parser.error("A1 cannot be a start or facing waypoint with --skip-a1")
    route = without_waypoint(route, "A1")
  course = CourseMap.load()
  if args.simplified:
    outbound, returning = build_waypoint_paths(route, course)
    smoothed = []
  else:
    outbound, returning, smoothed = build_paths(route, course)
  start_path = returning if args.start_direction == "return" else outbound
  start = (start_before_waypoint(route, course, start_path, args.start_waypoint, args.start_lead_m,
                                 face_waypoint=args.face_waypoint)
           if args.start_waypoint else None)
  print(f"Student map: {args.map_mode}; route: {outbound.length:.2f} m out, "
        f"{returning.length:.2f} m back; "
        f"{'straight segments and in-place turns' if args.simplified else 'smoothed corners: ' + (', '.join(smoothed) or 'none')}")
  if actor_cls is DepthStudentActor:
    print(f"Depth student: {DEPTH_PITCH_DEG:.0f}° torso camera, 64x64 depth, "
          f"{obs_dim} observations. Open Controls > Camera Feeds in Viser.")
  torch.manual_seed(args.seed)
  cfg = student_course_env_cfg(args.map_mode, map_cfg, history_length=history_length)
  if actor_cls is FpmStudentActor:
    cfg = attach_fpm_observations(cfg, args.map_mode)
  if actor_cls is DepthStudentActor:
    cfg = attach_student_depth(cfg)
  if args.head_camera:
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (head_camera_cfg(),)
  if start is not None:
    configure_course_spawn(cfg, course, start)
    facing = f", facing {args.face_waypoint}" if args.face_waypoint else ""
    print(f"Starting {args.start_lead_m:.2f} m before {args.start_waypoint} at "
          f"CAD ({start.xy[0]:.2f}, {start.xy[1]:.2f}), heading {start.yaw:.2f} rad{facing}")
  if args.viewer == "viser":
    # The normal terrain dots are ground truth, not the student's input map.
    for sensor in cfg.scene.sensors or ():
      if sensor.name == "terrain_scan":
        sensor.debug_vis = False
  cfg.seed = args.seed
  agent_cfg = load_rl_cfg(TASK)
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"),
                           clip_actions=agent_cfg.clip_actions)
  try:
    obs = env.get_observations()
    policy = actor_cls(obs, {"student": ["student"]}, "student").to("cpu")
    policy.load_state_dict(saved["student"], strict=True)
    policy.eval()
    output = (args.output or TRAINING / "logs" / "student_route_eval" /
              (datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_" + args.map_mode))
    evaluator_cls = FpmWarmupRouteEvaluation if actor_cls is FpmStudentActor else RouteEvaluation
    evaluator = evaluator_cls(env, StudentMapPolicy(policy), route, course, outbound, returning,
                              output, args.max_seconds, record_metrics=not args.no_log,
                              start_s=start.progress_s if start else 0.0,
                              simplified=args.simplified, start_phase=args.start_direction,
                              stop_after_m=args.stop_after_m)
    evaluator.checkpoint = args.checkpoint.resolve()
    evaluator.route_path = args.route.resolve()
    try:
      if args.viewer == "viser":
        viewer_cls = FpmStudentRouteViewer if actor_cls is FpmStudentActor else StudentRouteViewer
        viewer = viewer_cls(evaluator)
        if args.map_mode == "clean":
          viewer.map_heading = "Ground truth elevation map"
          viewer.map_description = "Exact terrain heights, including the 0.6 m circle"
        if args.start_paused:
          evaluator.policy(env.get_observations())  # populate the map without stepping physics
          viewer.pause()
        print(f"Open http://localhost:{viewer._server.get_port()} to see the route and robot.")
        viewer.run()
      elif args.viewer == "native":
        NativeRouteViewer(evaluator).run()
      else:
        with torch.inference_mode():
          while evaluator.status == "running":
            evaluator.step()
    finally:
      evaluator.finish("stopped")
  finally:
    env.close()


if __name__ == "__main__":
  main()
