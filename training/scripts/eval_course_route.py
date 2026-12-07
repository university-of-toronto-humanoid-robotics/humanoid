"""Evaluate a rough height-map checkpoint on the competition Mobility Trial route.

From training/:
  python scripts/eval_course_route.py --viewer viser
  python scripts/eval_course_route.py --viewer none --max-seconds 2
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import csv
from datetime import datetime
import json
from pathlib import Path
import traceback

import _setup  # noqa: F401  (registers the local tasks)
import mujoco
import numpy as np
import torch

from evaluation.camera_footprint import ground_footprint_corners
from evaluation.route import (
  COURSE_START_XY,
  ROUTE,
  CourseMap,
  RouteFollower,
  RouteStart,
  build_paths,
  build_waypoint_paths,
  load_route,
  start_before_waypoint,
  without_waypoint,
)
from g1_comp.camera import fpv_enabled, head_camera_cfg
from g1_comp.student_depth import SENSOR_NAME
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer
from mjlab.viewer.base import VerbosityLevel


TRAINING = Path(__file__).resolve().parents[1]
TASK = "G1-Course-HeightMap"
DEFAULT_CHECKPOINT = TRAINING / "models" / "old" / "best_g1_rough_heightmap" / "model_5996.pt"


class RouteEvaluation:
  """Owns one trial, including velocity commands, foot targets, and logs."""

  def __init__(self, env, policy, route: dict, course: CourseMap,
               outbound, returning, output: Path, max_seconds: float,
               record_metrics: bool = True, start_s: float = 0.0,
               simplified: bool = False, start_phase: str = "outbound",
               stop_after_m: float | None = None) -> None:
    self.env = env
    self.base = env.unwrapped
    self.policy = policy
    self.route = route
    self.course = course
    self.outbound = outbound
    self.returning = returning
    self.output = output
    self.max_seconds = max_seconds
    self.record_metrics = record_metrics
    self.start_s = start_s
    self.start_phase = start_phase
    self.stop_after_m = stop_after_m
    self.simplified = simplified
    self.robot = self.base.scene["robot"]
    self.foot_contacts = self.base.scene["feet_ground_contact"]
    self.twist = self.base.command_manager.get_term("twist")
    self.foot_ids, _ = self.robot.find_sites(("left_foot", "right_foot"))
    self.origin_xy = self.base.scene.env_origins[0, :2].cpu().numpy().copy()
    self.trial_no = 0
    self._csv_file = None
    self.start_trial()

  def cad_xy(self) -> np.ndarray:
    world_xy = self.robot.data.root_link_pos_w[0, :2].detach().cpu().numpy()
    return world_xy - self.origin_xy + COURSE_START_XY

  def _write_command(self, vx: float, vy: float, yaw_rate: float) -> None:
    self.twist.time_left.fill_(1e9)
    self.twist.is_heading_env.fill_(False)
    self.twist.is_standing_env.fill_(False)
    self.twist.vel_command_b[0] = torch.tensor(
      [vx, vy, yaw_rate], device=self.base.device, dtype=self.twist.vel_command_b.dtype
    )

  def start_trial(self) -> None:
    self.trial_no += 1
    self.follower = RouteFollower(self.route, self.outbound, self.returning,
                                  simplified=self.simplified)
    self.follower.reset(self.start_s, self.start_phase)
    self.status = "running"
    self.step_count = 0
    self.error_sum = 0.0
    self.error_square_sum = 0.0
    self.error_max = 0.0
    self.last_cross_track = 0.0
    self.progress = (self.start_s + (self.outbound.length if self.start_phase == "return" else 0.0)) / (2 * self.outbound.length)
    self.start_progress = self.progress
    goals = self.follower._goals()
    self.next_goal = goals[self.follower.goal_index]["id"]
    self.measured_vx = 0.0
    self.measured_yaw_rate = 0.0
    self.target_vx = 0.0
    self.target_yaw_rate = 0.0
    self.command_vx = 0.0
    self.foot_hits: dict[str, list[dict]] = {"outbound": [], "return": []}
    self._seen: dict[str, set[str]] = {"outbound": set(), "return": set()}
    if self.record_metrics:
      self.output.mkdir(parents=True, exist_ok=True)
      (self.output / "route.json").write_text(json.dumps(self.route, indent=2) + "\n")
      self._csv_file = (self.output / f"trial_{self.trial_no:03d}.csv").open("w", newline="")
      self.writer = csv.writer(self._csv_file)
      self.writer.writerow(("time_s", "phase", "cad_x", "cad_y", "heading_rad", "progress",
                            "cross_track_m", "next_goal", "target_vx", "measured_vx",
                            "cmd_vx", "cmd_vy", "cmd_yaw", "target_yaw_rate", "measured_yaw_rate"))
    self._write_command(0, 0, 0)

  def _check_foot_targets(self) -> None:
    phase = self.follower.phase
    if phase not in self.foot_hits:
      return
    foot_xy_w = self.robot.data.site_pos_w[0, self.foot_ids, :2].detach().cpu().numpy()
    foot_xy = foot_xy_w - self.origin_xy + COURSE_START_XY
    contact_found = self.foot_contacts.data.found
    assert contact_found is not None
    touching_ground = contact_found[0].detach().cpu().numpy() > 0
    points = self.route["waypoints"]
    targets = points[1:] if phase == "outbound" else list(reversed(points[:-1]))
    for p in targets:
      if p["kind"] not in {"goal", "start", "end"} or p["id"] in self._seen[phase]:
        continue
      within = np.linalg.norm(foot_xy - [p["x"], p["y"]], axis=1) <= self.route["goal_radius_m"]
      touched = np.flatnonzero(touching_ground & within)
      if len(touched):
        self._seen[phase].add(p["id"])
        event = {"goal": p["id"], "foot": ("left", "right")[int(touched[0])],
                 "time_s": round(self.step_count * self.base.step_dt, 3)}
        self.foot_hits[phase].append(event)
        print(f"[{phase}] foot contacted {p['id']} at {event['time_s']:.2f} s")

  def step(self) -> None:
    if self.status != "running":
      return
    cad_xy = self.cad_xy()
    if self.record_metrics:
      self._check_foot_targets()
    yaw = float(self.robot.data.heading_w[0].item())
    self.measured_vx = float(self.robot.data.root_link_lin_vel_b[0, 0].item())
    self.measured_yaw_rate = float(self.robot.data.root_link_ang_vel_b[0, 2].item())
    command = self.follower.update(cad_xy, yaw, self.measured_vx, self.base.step_dt,
                                   measured_yaw_rate=self.measured_yaw_rate)
    self.target_vx = self.follower.target_vx
    self.target_yaw_rate = self.follower.target_yaw_rate
    self.command_vx = command.vx
    self.progress = command.progress
    self.next_goal = command.next_goal
    if command.phase == "complete":
      self.finish("complete")
      return
    self._write_command(command.vx, command.vy, command.yaw_rate)
    with torch.no_grad():
      obs = self.env.get_observations()  # after writing twist, so policy sees this command
      action = self.policy(obs)
      _, _, dones, _ = self.env.step(action)
    self.step_count += 1
    error = command.cross_track
    self.last_cross_track = error
    if self.record_metrics:
      self.error_sum += error
      self.error_square_sum += error * error
      self.error_max = max(self.error_max, error)
      self.writer.writerow((round((self.step_count - 1) * self.base.step_dt, 3), command.phase,
                            round(float(cad_xy[0]), 4), round(float(cad_xy[1]), 4),
                            round(yaw, 4), round(command.progress, 5), round(error, 4),
                            command.next_goal, round(self.target_vx, 4), round(self.measured_vx, 4),
                            round(command.vx, 4), round(command.vy, 4),
                            round(command.yaw_rate, 4), round(self.target_yaw_rate, 4),
                            round(self.measured_yaw_rate, 4)))
    if bool(dones[0].item()):
      self.finish("fall" if bool(self.base.reset_terminated[0].item()) else "env_timeout")
    else:
      if self.record_metrics:
        self._check_foot_targets()
      if (self.stop_after_m is not None and
          (self.progress - self.start_progress) * (2 * self.outbound.length) >= self.stop_after_m):
        self.finish("segment_complete")
      elif self.step_count * self.base.step_dt >= self.max_seconds:
        self.finish("timeout")

  def finish(self, status: str) -> None:
    if self.status != "running":
      return
    self.status = status
    self.target_vx = 0.0
    self.target_yaw_rate = 0.0
    self.command_vx = 0.0
    self._write_command(0, 0, 0)
    if not self.record_metrics:
      print(f"Trial {self.trial_no}: {status}")
      return
    n = max(1, self.step_count)
    summary = {
      "status": status,
      "checkpoint": str(self.checkpoint),
      "route": str(self.route_path),
      "time_s": round(self.step_count * self.base.step_dt, 3),
      "falls": int(status == "fall"),
      "progress_fraction": round(self.progress, 4),
      "mean_cross_track_m": round(self.error_sum / n, 4),
      "rms_cross_track_m": round((self.error_square_sum / n) ** 0.5, 4),
      "max_cross_track_m": round(self.error_max, 4),
      "foot_hits": self.foot_hits,
    }
    (self.output / f"trial_{self.trial_no:03d}_summary.json").write_text(
      json.dumps(summary, indent=2) + "\n"
    )
    if self._csv_file is not None:
      self._csv_file.close()
      self._csv_file = None
    print(f"Trial {self.trial_no}: {status}, progress {self.progress:.1%}, "
          f"RMS path error {summary['rms_cross_track_m']:.2f} m")
    print(f"Results: {self.output}")

  def reset_trial(self) -> None:
    self.finish("manual_reset")
    self.start_trial()


class RouteViewer(ViserPlayViewer):
  def __init__(self, evaluator: RouteEvaluation) -> None:
    super().__init__(evaluator.env, evaluator.policy, verbosity=VerbosityLevel.INFO)
    self.evaluator = evaluator

  def setup(self) -> None:
    super().setup()
    ev = self.evaluator
    origin = ev.origin_xy
    sensors = self.env.unwrapped.scene.sensors
    # The depth student looks through its policy camera. The optional head
    # camera is a separate RGB view and should not steal the ground outline.
    self._footprint_camera = sensors.get(SENSOR_NAME) or sensors.get("head_camera")
    self._footprint = None
    for name, path, color in (("outbound", ev.outbound, (0, 220, 255)),
                              ("return", ev.returning, (255, 110, 0))):
      xy = path.xy[::10]
      if not np.array_equal(xy[-1], path.xy[-1]):
        xy = np.vstack((xy, path.xy[-1]))
      z = ev.course.heights_at(xy) + 0.07
      xyz = np.column_stack((xy - COURSE_START_XY + origin, z))
      self._server.scene.add_line_segments(
        f"/fixed_bodies/mobility_route/{name}",
        np.stack((xyz[:-1], xyz[1:]), axis=1), colors=color,
        thickness=0.025 if name == "outbound" else 0.014,
      )
    for p in ev.route["waypoints"]:
      if p["kind"] not in {"goal", "start", "end"}:
        continue
      centre = np.array([p["x"], p["y"]])
      angle = np.linspace(0, 2 * np.pi, 41)
      xy = centre + ev.route["goal_radius_m"] * np.column_stack((np.cos(angle), np.sin(angle)))
      z = ev.course.heights_at(xy) + 0.09
      xyz = np.column_stack((xy - COURSE_START_XY + origin, z))
      self._server.scene.add_line_segments(
        f"/fixed_bodies/mobility_route/goal_{p['id']}",
        np.stack((xyz[:-1], xyz[1:]), axis=1), colors=(255, 225, 55), thickness=0.014,
      )
      self._server.scene.add_label(
        f"/fixed_bodies/mobility_route/label_{p['id']}", p["id"],
        position=(float(centre[0] - COURSE_START_XY[0] + origin[0]),
                  float(centre[1] - COURSE_START_XY[1] + origin[1]),
                  float(ev.course.heights_at(centre) + 0.22)),
      )
    with self._server.gui.add_folder("Mobility route"):
      self._route_info = self._server.gui.add_html("Starting route evaluation...")
      if self._footprint_camera is not None:
        self._footprint = self._server.scene.add_line_segments(
          "/fixed_bodies/mobility_route/camera_ground_footprint",
          np.zeros((32, 2, 3), dtype=np.float32),
          colors=(40, 255, 80), thickness=0.025, visible=False,
        )
        self._footprint_toggle = self._server.gui.add_checkbox(
          "Camera ground footprint", initial_value=True,
        )
    self._refresh_info()

  def _update_camera_footprint(self) -> None:
    if self._footprint is None:
      return
    if not self._footprint_toggle.value:
      self._footprint.visible = False
      return
    sim = self.env.unwrapped.sim
    camera = self._footprint_camera
    index = camera.camera_idx
    pos = sim.data.cam_xpos[0, index].cpu().numpy()
    rot = sim.data.cam_xmat[0, index].cpu().numpy().reshape(3, 3)
    ev = self.evaluator
    try:
      ground_z = float(ev.course.heights_at(ev.cad_xy()))
    except ValueError:
      self._footprint.visible = False
      return
    corners = ground_footprint_corners(
      pos, rot, float(sim.mj_model.cam_fovy[index]),
      camera.cfg.width / camera.cfg.height, ground_z,
    )
    if corners is None:
      self._footprint.visible = False
      return

    # Sample each edge so the outline follows ramps and stair treads. Where a
    # projected point falls on a wall or outside the map, keep the ground plane.
    t = (np.arange(8) / 8)[:, None]
    boundary_xy = np.concatenate([
      (1 - t) * corners[i, :2] + t * corners[(i + 1) % 4, :2]
      for i in range(4)
    ])
    cad_xy = boundary_xy - ev.origin_xy + COURSE_START_XY
    course = ev.course
    i = np.rint((cad_xy[:, 0] - course.x0) / course.res).astype(int)
    j = np.rint((cad_xy[:, 1] - course.y0) / course.res).astype(int)
    inside = (i >= 0) & (i < course.heights.shape[0]) & (j >= 0) & (j < course.heights.shape[1])
    i = np.clip(i, 0, course.heights.shape[0] - 1)
    j = np.clip(j, 0, course.heights.shape[1] - 1)
    z = np.where(inside & (course.clearance[i, j] > 0), course.heights[i, j], ground_z) + 0.06
    points = np.column_stack((boundary_xy, z)).astype(np.float32)
    self._footprint.points = np.stack((points, np.roll(points, -1, axis=0)), axis=1)
    self._footprint.visible = True

  def sync_env_to_viewer(self) -> None:
    super().sync_env_to_viewer()
    self._update_camera_footprint()

  def _refresh_info(self) -> None:
    ev = self.evaluator
    info = (
      f"<b>Status:</b> {ev.status}<br>"
      f"<b>Phase:</b> {ev.follower.phase}<br>"
      f"<b>Commands:</b> {'straight walk or turn in place' if ev.follower.simplified else 'look-ahead'}<br>"
      f"<b>Next target:</b> {ev.next_goal or '—'}<br>"
      f"<b>Progress:</b> {ev.progress:.1%}<br>"
      f"<b>Forward speed (target / measured / command):</b> "
      f"{ev.target_vx:.2f} / {ev.measured_vx:.2f} / {ev.command_vx:.2f} m/s<br>"
    )
    if ev.record_metrics:
      info += (
        f"<b>Path error:</b> {ev.last_cross_track:.2f} m<br>"
        f"<b>Foot target contacts:</b> {sum(map(len, ev.foot_hits.values()))}<br>"
      )
    info += f"<b>Time:</b> {ev.step_count * ev.base.step_dt:.1f} s"
    self._route_info.content = info

  def _execute_step(self) -> bool:
    try:
      self.evaluator.step()
      self._step_count += 1
      self._stats_steps += 1
      if self.evaluator.step_count % 25 == 0 or self.evaluator.status != "running":
        self._refresh_info()
      if self.evaluator.status != "running":
        self.pause()
      return True
    except Exception:
      self._last_error = traceback.format_exc()
      self.log(self._last_error, VerbosityLevel.SILENT)
      self.pause()
      return False

  def reset_environment(self) -> None:
    super().reset_environment()
    self.evaluator.reset_trial()
    self._refresh_info()


class NativeRouteViewer(NativeMujocoViewer):
  """Run the same route controller in a local MuJoCo window."""

  def __init__(self, evaluator: RouteEvaluation) -> None:
    super().__init__(evaluator.env, evaluator.policy, verbosity=VerbosityLevel.INFO)
    self.evaluator = evaluator
    self.route_lines: list[tuple[np.ndarray, np.ndarray, tuple[float, ...], float]] = []
    self.goal_markers: list[tuple[np.ndarray, str]] = []
    self._prepare_route()

  def _prepare_route(self) -> None:
    ev = self.evaluator
    offset = ev.origin_xy - COURSE_START_XY
    for path, color, width in ((ev.outbound, (0.0, 0.85, 1.0, 1.0), 3.0),
                               (ev.returning, (1.0, 0.43, 0.0, 1.0), 2.0)):
      xy = path.xy[::10]
      if not np.array_equal(xy[-1], path.xy[-1]):
        xy = np.vstack((xy, path.xy[-1]))
      xyz = np.column_stack((xy + offset, ev.course.heights_at(xy) + 0.07))
      self.route_lines.extend((a, b, color, width) for a, b in zip(xyz[:-1], xyz[1:]))
    for point in ev.route["waypoints"]:
      if point["kind"] not in {"goal", "start", "end"}:
        continue
      centre = np.array([point["x"], point["y"]])
      angle = np.linspace(0, 2 * np.pi, 41)
      xy = centre + ev.route["goal_radius_m"] * np.column_stack((np.cos(angle), np.sin(angle)))
      xyz = np.column_stack((xy + offset, ev.course.heights_at(xy) + 0.09))
      self.route_lines.extend((a, b, (1.0, 0.88, 0.2, 1.0), 2.0)
                              for a, b in zip(xyz[:-1], xyz[1:]))
      self.goal_markers.append((np.array([*centre + offset, ev.course.heights_at(centre) + 0.15]),
                                point["id"]))

  def _update_debug_visualizers(self, viewer: mujoco.viewer.Handle) -> None:
    super()._update_debug_visualizers(viewer)
    scene = viewer.user_scn
    for start, end, color, width in self.route_lines:
      if scene.ngeom >= scene.maxgeom:
        break
      geom = scene.geoms[scene.ngeom]
      scene.ngeom += 1
      mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3),
                         np.zeros(3), np.zeros(9), np.asarray(color, dtype=np.float32))
      mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, width, start, end)
      geom.category = mujoco.mjtCatBit.mjCAT_DECOR
    for pos, label in self.goal_markers:
      if scene.ngeom >= scene.maxgeom:
        break
      geom = scene.geoms[scene.ngeom]
      scene.ngeom += 1
      mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.045, 0, 0]),
                         pos, np.eye(3).ravel(), np.array([1.0, 0.88, 0.2, 1.0]))
      geom.category = mujoco.mjtCatBit.mjCAT_DECOR
      geom.label = label

  def _set_status_overlay(self, viewer: mujoco.viewer.Handle) -> None:
    ev = self.evaluator
    viewer.set_texts((
      mujoco.mjtFontScale.mjFONTSCALE_150.value,
      mujoco.mjtGridPos.mjGRID_TOPLEFT.value,
      "Status\nPhase\nNext target\nProgress\nSpeed target / actual / command\nTime",
      f"{ev.status}\n{ev.follower.phase}\n{ev.next_goal or '—'}\n"
      f"{ev.progress:.1%}\n{ev.target_vx:.2f} / {ev.measured_vx:.2f} / {ev.command_vx:.2f} m/s\n"
      f"{ev.step_count * ev.base.step_dt:.1f} s",
    ))

  def _execute_step(self) -> bool:
    try:
      self.evaluator.step()
      self._step_count += 1
      self._stats_steps += 1
      if self.evaluator.status != "running":
        self.pause()
      return True
    except Exception:
      self._last_error = traceback.format_exc()
      self.log(self._last_error, VerbosityLevel.SILENT)
      self.pause()
      return False

  def reset_environment(self) -> None:
    super().reset_environment()
    self.evaluator.reset_trial()


def configure_course_spawn(cfg, course: CourseMap, start: RouteStart) -> None:
  """Apply a CAD-frame route start to the course's fixed root reset event."""
  offset = start.xy - COURSE_START_XY
  z_offset = start.ground_height - float(course.heights_at(COURSE_START_XY))
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (float(offset[0]),) * 2,
    "y": (float(offset[1]),) * 2,
    "z": (z_offset,) * 2,
    "yaw": (start.yaw,) * 2,
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
  parser.add_argument("--route", type=Path, default=ROUTE)
  parser.add_argument("--skip-a1", action="store_true",
                      help="Remove A1 from the route and go directly from P4 to A2")
  parser.add_argument("--noisy-map", action="store_true",
                      help="Give the actor the ROS-like student height map instead of the clean scan")
  parser.add_argument("--start-waypoint", help="Start before an outbound route waypoint, e.g. P8")
  parser.add_argument("--start-lead-m", type=float, default=0.5,
                      help="Distance before the chosen waypoint; 0 starts at it (default: 0.5)")
  parser.add_argument("--face-waypoint",
                      help="Aim the spawn at this waypoint instead of along the route")
  parser.add_argument("--viewer", choices=("viser", "native", "none"), default="viser")
  parser.add_argument("--head-camera", action="store_true",
                      help="Show the head camera RGB/depth feed and ground footprint in Viser")
  parser.add_argument("--max-seconds", type=float, default=300.0)
  parser.add_argument("--output", type=Path)
  parser.add_argument("--no-log", action="store_true", help="Visualize without recording metrics or writing files")
  parser.add_argument("--simplified", action="store_true",
                      help="Walk each waypoint straight, then turn in place. "
                           "Never command forward speed and yaw at the same time.")
  args = parser.parse_args()
  if not args.checkpoint.is_file():
    parser.error(f"Checkpoint not found: {args.checkpoint}")
  if args.max_seconds <= 0:
    parser.error("--max-seconds must be positive")
  if args.face_waypoint and not args.start_waypoint:
    parser.error("--face-waypoint requires --start-waypoint")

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
  start = (start_before_waypoint(route, course, outbound, args.start_waypoint, args.start_lead_m,
                                 face_waypoint=args.face_waypoint)
           if args.start_waypoint else None)
  print(f"Route: {outbound.length:.2f} m out, {returning.length:.2f} m back; "
        f"{'straight segments and in-place turns' if args.simplified else 'smoothed corners: ' + (', '.join(smoothed) or 'none')}")
  cfg = load_env_cfg(TASK, play=True)
  if args.noisy_map:
    from g1_comp.env_cfgs import use_student_actor_scan
    use_student_actor_scan(cfg)
    print("Actor height map: ROS-like student map.")
  if args.head_camera or fpv_enabled():
    if not any(sensor.name == "head_camera" for sensor in cfg.scene.sensors or ()):
      cfg.scene.sensors = (cfg.scene.sensors or ()) + (head_camera_cfg(),)
    print("Head camera enabled: open Controls > Camera Feeds in Viser.")
  if start is not None:
    configure_course_spawn(cfg, course, start)
    facing = f", facing {args.face_waypoint}" if args.face_waypoint else ""
    print(f"Starting {args.start_lead_m:.2f} m before {args.start_waypoint} at "
          f"CAD ({start.xy[0]:.2f}, {start.xy[1]:.2f}), heading {start.yaw:.2f} rad{facing}")
  agent_cfg = load_rl_cfg(TASK)
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"),
                           clip_actions=agent_cfg.clip_actions)
  try:
    runner = load_runner_cls(TASK)(env, asdict(agent_cfg), device="cpu")
    runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True,
                map_location="cpu")
    policy = runner.get_inference_policy(device="cpu")
    output = args.output or TRAINING / "logs" / "route_eval" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    evaluator = RouteEvaluation(env, policy, route, course, outbound, returning,
                                output, args.max_seconds, record_metrics=not args.no_log,
                                start_s=start.progress_s if start else 0.0,
                                simplified=args.simplified)
    evaluator.checkpoint = args.checkpoint.resolve()
    evaluator.route_path = args.route.resolve()
    try:
      if args.viewer == "viser":
        viewer = RouteViewer(evaluator)
        print(f"Open http://localhost:{viewer._server.get_port()} to see the route and robot.")
        viewer.run()
      elif args.viewer == "native":
        NativeRouteViewer(evaluator).run()
      else:
        while evaluator.status == "running":
          evaluator.step()
    finally:
      evaluator.finish("stopped")
  finally:
    env.close()


if __name__ == "__main__":
  main()
