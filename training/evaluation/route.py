"""CAD-frame route geometry and a look-ahead velocity follower.

The geometry check screens the robot centre against a 2D obstacle mask. It
cannot prove that a full humanoid body clears walls, rails, or overhangs.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HEIGHTMAP = ROOT / "sim" / "competition" / "course_heightmap.npz"
ROUTE = HERE / "mobility_route.json"
COURSE_START_XY = np.array([11.0, 4.21])
RAMP_SPEED = 0.45  # m/s before the usual slowdown near a target
STAIR_SPEED = 0.30  # m/s through the stairs after C2
CRUISE_SPEED = 0.30  # m/s on the rest of the route
DOOR_SPEED = 0.20  # m/s through the doorway; kept inside the terrain-teacher range
# Terrain teachers walk at 0.2–0.8 m/s, |vy| ≤ 0.1 m/s, and |yaw| ≤ 0.5 rad/s.
TEACHER_MIN_VX = 0.20
TEACHER_MAX_VX = 0.80
TEACHER_MAX_VY = 0.10
TEACHER_MAX_YAW = 0.50
# Terrain teachers turn with heading stiffness 1, so yaw command equals the heading error.
TEACHER_HEADING_GAIN = 1.0
SPEED_KP = 0.8
SPEED_FILTER_SECONDS = 0.30
# Small forward-speed PI boost for the smoothed route. The integral is bounded
# and disabled while the robot is turning toward the path.
SPEED_PI_KP = 0.15
SPEED_PI_KI = 0.10
SPEED_PI_INTEGRAL_LIMIT = 1.5
SPEED_PI_MAX_BOOST = 0.15
SPEED_PI_MAX_HEADING_ERROR = math.radians(20)
YAW_RATE_KP = 0.8
YAW_RATE_FILTER_SECONDS = 0.30
# Simplified mode turns in place once heading error exceeds the enter band, and
# starts walking again only after it is back inside the exit band.
SIMPLIFIED_TURN_ENTER = math.radians(10)
SIMPLIFIED_TURN_EXIT = math.radians(4)


def without_waypoint(route: dict, waypoint_id: str) -> dict:
  """Return a route without one waypoint; leave the editable route file intact."""
  points = [point for point in route["waypoints"] if point["id"] != waypoint_id]
  if len(points) != len(route["waypoints"]) - 1:
    raise ValueError(f"Route must contain exactly one {waypoint_id} waypoint")
  return {**route, "waypoints": points}


def obstacle_mask(heights: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
  """Fixed walls and fixtures, with elevated stairs/landing left traversable."""
  stairs = (2.42 <= x) & (x <= 3.72) & (4.62 <= y) & (y <= 5.27)
  landing = (1.22 <= x) & (x <= 2.44) & (3.02 <= y) & (y <= 5.32)
  inside_lane = (1.22 <= x) & (x <= 12.19) & (3.00 <= y) & (y <= 5.42)
  return (~inside_lane) | ((heights > 0.55) & ~(stairs | landing))


@dataclass
class CourseMap:
  heights: np.ndarray
  x0: float
  y0: float
  res: float
  clearance: np.ndarray

  @classmethod
  def load(cls, path: Path = HEIGHTMAP) -> CourseMap:
    with np.load(path) as data:
      heights = data["heights"]
      x0, y0, res = (float(data[k]) for k in ("x0", "y0", "res"))
    x = x0 + np.arange(heights.shape[0])[:, None] * res
    y = y0 + np.arange(heights.shape[1])[None, :] * res
    clearance = distance_transform_edt(~obstacle_mask(heights, x, y)) * res
    return cls(heights, x0, y0, res, clearance)

  def indices(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xy = np.asarray(xy)
    i = np.rint((xy[..., 0] - self.x0) / self.res).astype(int)
    j = np.rint((xy[..., 1] - self.y0) / self.res).astype(int)
    if ((i < 0) | (i >= self.heights.shape[0]) | (j < 0) | (j >= self.heights.shape[1])).any():
      raise ValueError("Route point leaves the CAD height map")
    return i, j

  def clearance_at(self, xy: np.ndarray) -> np.ndarray:
    i, j = self.indices(xy)
    return self.clearance[i, j]

  def heights_at(self, xy: np.ndarray) -> np.ndarray:
    i, j = self.indices(xy)
    return self.heights[i, j]


def load_route(path: Path = ROUTE) -> dict:
  route = json.loads(path.read_text())
  if route["return_path"] != "reverse_outbound":
    raise ValueError("Only reverse_outbound is supported")
  points = route["waypoints"]
  if len(points) < 2 or len({p["id"] for p in points}) != len(points):
    raise ValueError("Route must have at least two waypoints with unique IDs")
  return route


def path_xy(point: dict) -> np.ndarray:
  """Route point, which may sit inside a target circle away from a wall."""
  return np.array([point.get("path_x", point["x"]),
                   point.get("path_y", point["y"])], dtype=float)


def _route_coords(route: dict) -> np.ndarray:
  coords = np.array([path_xy(p) for p in route["waypoints"]])
  for p, coord in zip(route["waypoints"], coords):
    if p["kind"] in {"goal", "end"} and np.linalg.norm(coord - [p["x"], p["y"]]) > float(route["goal_radius_m"]):
      raise ValueError(f"Route point for {p['id']} leaves its target circle")
  return coords


def _line(a: np.ndarray, b: np.ndarray, step: float) -> np.ndarray:
  n = max(2, math.ceil(float(np.linalg.norm(b - a)) / step) + 1)
  return np.linspace(a, b, n)


def _corner_curve(before: np.ndarray, corner: np.ndarray, after: np.ndarray,
                  cutback: float, step: float) -> np.ndarray:
  incoming = (corner - before) / np.linalg.norm(corner - before)
  outgoing = (after - corner) / np.linalg.norm(after - corner)
  a, b = corner - cutback * incoming, corner + cutback * outgoing
  n = max(6, math.ceil(2 * cutback / step) + 1)
  t = np.linspace(0.0, 1.0, n)[:, None]
  return (1 - t) ** 2 * a + 2 * (1 - t) * t * corner + t ** 2 * b


@dataclass
class RoutePath:
  xy: np.ndarray
  s: np.ndarray
  goal_s: dict[str, float]

  @property
  def length(self) -> float:
    return float(self.s[-1])

  def point_at(self, distance: float) -> np.ndarray:
    distance = float(np.clip(distance, 0.0, self.length))
    return np.array([np.interp(distance, self.s, self.xy[:, axis]) for axis in (0, 1)])

  def nearest(self, xy: np.ndarray, previous_s: float, window: float = 1.0) -> tuple[float, float]:
    """Search only nearby arc length so the ramp Z and return cannot skip ahead."""
    keep = (self.s >= max(0.0, previous_s - 0.1)) & (self.s <= previous_s + window)
    candidates = np.flatnonzero(keep)
    nearest = int(candidates[np.argmin(np.linalg.norm(self.xy[candidates] - xy, axis=1))])
    return max(previous_s, float(self.s[nearest])), float(np.linalg.norm(self.xy[nearest] - xy))


@dataclass
class RouteStart:
  xy: np.ndarray
  yaw: float
  ground_height: float
  progress_s: float


def start_before_waypoint(route: dict, course: CourseMap, path: RoutePath,
                          waypoint_id: str, lead_m: float = 0.5,
                          face_waypoint: str | None = None) -> RouteStart:
  """Pick a route-aligned spawn shortly before a named outbound waypoint.

  A zero lead on a goal or the finish counts that point as already reached, so
  the follower starts toward the next target. ``face_waypoint`` aims the spawn
  at that point instead of along the local route tangent.
  """
  if lead_m < 0:
    raise ValueError("Start lead distance must be nonnegative")
  point = next((p for p in route["waypoints"] if p["id"] == waypoint_id), None)
  if point is None:
    raise ValueError(f"Unknown route waypoint {waypoint_id!r}")
  target = path_xy(point)
  index = int(np.argmin(np.linalg.norm(path.xy - target, axis=1)))
  progress_s = max(0.0, float(path.s[index]) - lead_m)
  xy = path.point_at(progress_s)
  before = path.point_at(max(0.0, progress_s - 0.15))
  after = path.point_at(min(path.length, progress_s + 0.15))
  yaw = math.atan2(float(after[1] - before[1]), float(after[0] - before[0]))
  if face_waypoint is not None:
    face = next((p for p in route["waypoints"] if p["id"] == face_waypoint), None)
    if face is None:
      raise ValueError(f"Unknown route waypoint {face_waypoint!r}")
    delta = path_xy(face) - xy
    if float(np.linalg.norm(delta)) < 1e-6:
      raise ValueError("Face waypoint is at the spawn point")
    yaw = math.atan2(float(delta[1]), float(delta[0]))
  route_s = progress_s
  if lead_m == 0 and point["kind"] in {"goal", "end"}:
    route_s = min(path.length, float(path.s[index]) + 1e-3)
  return RouteStart(xy, yaw, float(course.heights_at(xy)), route_s)


def build_paths(route: dict, course: CourseMap) -> tuple[RoutePath, RoutePath, list[str]]:
  """Smooth free via-point corners and reject any resulting path near a wall."""
  points = route["waypoints"]
  coords = _route_coords(route)
  if (np.linalg.norm(np.diff(coords, axis=0), axis=1) < 1e-6).any():
    raise ValueError("Consecutive waypoints must differ")
  margin = float(route["wall_clearance_m"])
  step = course.res / 2
  curves: dict[int, np.ndarray] = {}
  smoothed = []
  for i in range(1, len(points) - 1):
    p = points[i]
    if p["kind"] != "via" or not p.get("smooth", True):
      continue
    before, corner, after = coords[i - 1:i + 2]
    in_len = float(np.linalg.norm(corner - before))
    out_len = float(np.linalg.norm(after - corner))
    direction_change = np.dot((corner - before) / in_len, (after - corner) / out_len)
    if direction_change > 0.995:
      continue
    cutback = min(0.25, in_len * 0.25, out_len * 0.25)
    while cutback >= 0.02:
      curve = _corner_curve(before, corner, after, cutback, step)
      if float(course.clearance_at(curve).min()) >= margin:
        curves[i] = curve
        smoothed.append(p["id"])
        break
      cutback *= 0.5

  path = [coords[0]]
  for i in range(1, len(points)):
    end = curves[i][0] if i in curves else coords[i]
    path.extend(_line(path[-1], end, step)[1:])
    if i in curves:
      path.extend(curves[i][1:])
  xy = np.asarray(path)
  keep = np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-9]
  xy = xy[keep]
  minimum = float(course.clearance_at(xy).min())
  if minimum < margin:
    raise ValueError(f"Smoothed route clearance {minimum:.2f} m is below {margin:.2f} m")
  s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
  goal_s = {}
  for p, coord in zip(points, coords):
    if p["kind"] in {"start", "goal", "end"}:
      idx = int(np.argmin(np.linalg.norm(xy - coord, axis=1)))
      if np.linalg.norm(xy[idx] - coord) > 1e-6:
        raise ValueError(f"Target {p['id']} moved off the route during smoothing")
      goal_s[p["id"]] = float(s[idx])
  outbound = RoutePath(xy, s, goal_s)
  return outbound, _reversed_path(outbound), smoothed


def build_waypoint_paths(route: dict, course: CourseMap) -> tuple[RoutePath, RoutePath]:
  """Straight segments through every waypoint, with no corner smoothing."""
  points = route["waypoints"]
  coords = _route_coords(route)
  if (np.linalg.norm(np.diff(coords, axis=0), axis=1) < 1e-6).any():
    raise ValueError("Consecutive waypoints must differ")
  step = course.res / 2
  path = [coords[0]]
  for corner in coords[1:]:
    path.extend(_line(path[-1], corner, step)[1:])
  xy = np.asarray(path)
  keep = np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-9]
  xy = xy[keep]
  s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
  goal_s = {}
  for p, coord in zip(points, coords):
    if p["kind"] in {"start", "goal", "end"}:
      idx = int(np.argmin(np.linalg.norm(xy - coord, axis=1)))
      goal_s[p["id"]] = float(s[idx])
  outbound = RoutePath(xy, s, goal_s)
  return outbound, _reversed_path(outbound)


def _reversed_path(path: RoutePath) -> RoutePath:
  reverse_xy = path.xy[::-1].copy()
  reverse_s = path.length - path.s[::-1]
  reverse_goal_s = {name: path.length - distance for name, distance in path.goal_s.items()}
  return RoutePath(reverse_xy, reverse_s, reverse_goal_s)


@dataclass
class Command:
  vx: float
  vy: float
  yaw_rate: float
  cross_track: float
  progress: float
  phase: str
  next_goal: str | None


class RouteFollower:
  """Pure-pursuit-style look-ahead commands in the robot's body frame.

  With simplified=True, each waypoint segment is walked in a straight line and
  heading changes happen in place. Forward speed and yaw rate are never both
  nonzero. A heading error past 10 degrees stops the walk and turns; walking
  resumes once the error is back under 4 degrees, which corrects drift without
  steering through the turn.
  """

  def __init__(self, route: dict, outbound: RoutePath, returning: RoutePath,
               simplified: bool = False) -> None:
    self.route = route
    self.paths = {"outbound": outbound, "return": returning}
    self.radius = float(route["goal_radius_m"])
    self.simplified = simplified
    self.reset()

  def reset(self, start_s: float = 0.0, phase: str = "outbound") -> None:
    if not 0.0 <= start_s <= self.paths["outbound"].length:
      raise ValueError("Start progress is outside the outbound route")
    if phase not in ("outbound", "return"):
      raise ValueError("Start phase must be outbound or return")
    self.phase = phase
    self.progress_s = start_s
    self.goal_index = 0
    goals = self._goals()
    while (self.goal_index < len(goals) - 1 and
           self.paths[phase].goal_s[goals[self.goal_index]["id"]] < start_s - 1e-6):
      self.goal_index += 1
    self.target_vx = 0.0
    self.target_yaw_rate = 0.0
    self.filtered_vx: float | None = None
    self.speed_error_integral = 0.0
    self.filtered_yaw_rate: float | None = None
    self._turning = False
    self.segment_index = self._segment_index_at(start_s, phase) if self.simplified else 0

  def _goals(self) -> list[dict]:
    points = self.route["waypoints"]
    if self.phase == "outbound":
      return [p for p in points[1:] if p["kind"] in {"goal", "end"}]
    return [p for p in reversed(points[:-1]) if p["kind"] in {"goal", "start"}]

  def _segment_ends(self, phase: str) -> list[tuple[np.ndarray, np.ndarray]]:
    points = self.route["waypoints"]
    if phase == "return":
      points = list(reversed(points))
    coords = [path_xy(p) for p in points]
    return list(zip(coords, coords[1:]))

  def _segment_index_at(self, distance: float, phase: str) -> int:
    """Segment containing an arc length; a waypoint itself starts the next leg."""
    remaining = max(0.0, distance)
    segments = self._segment_ends(phase)
    for index, (start, end) in enumerate(segments):
      length = float(np.linalg.norm(end - start))
      if index == len(segments) - 1 or remaining < length - 1e-4:
        return index
      remaining -= length
    return 0

  def _advance_goals(self, cad_xy: np.ndarray) -> None:
    goals = self._goals()
    while self.goal_index < len(goals):
      goal = goals[self.goal_index]
      if np.linalg.norm(cad_xy - [goal["x"], goal["y"]]) > self.radius:
        break
      self.goal_index += 1
      self.speed_error_integral = 0.0
    if self.goal_index < len(goals):
      return
    if self.phase == "outbound":
      self.phase = "return"
      self.progress_s = 0.0
      self.goal_index = 0
      self.filtered_vx = None
      self.speed_error_integral = 0.0
      self.filtered_yaw_rate = None
      self._turning = False
      self.segment_index = 0
      return
    self.phase = "complete"

  def update(self, cad_xy: np.ndarray, yaw: float, measured_vx: float | None = None,
             dt: float = 0.02, measured_yaw_rate: float | None = None) -> Command:
    if self.phase == "complete":
      self.target_yaw_rate = 0.0
      return Command(0, 0, 0, 0, 1, "complete", None)
    self._advance_goals(cad_xy)
    if self.phase == "complete":
      self.target_yaw_rate = 0.0
      return Command(0, 0, 0, 0, 1, "complete", None)
    if self.simplified:
      return self._update_simplified(cad_xy, yaw, measured_vx, dt, measured_yaw_rate)

    path = self.paths[self.phase]
    self.progress_s, cross_track = path.nearest(cad_xy, self.progress_s)
    goals = self._goals()
    next_goal = goals[self.goal_index]
    goal_id = next_goal["id"]
    goal_xy = np.array([next_goal["x"], next_goal["y"]])
    goal_distance = float(np.linalg.norm(goal_xy - cad_xy))
    on_stairs = 2.3 <= cad_xy[0] <= 3.8
    near_door = 9.3 <= cad_xy[0] <= 10.8
    lookahead = 0.30 if on_stairs or near_door else 0.50
    target = path.point_at(min(self.progress_s + lookahead, path.goal_s[goal_id]))
    heading_error = math.atan2(math.sin(math.atan2(target[1] - cad_xy[1], target[0] - cad_xy[0]) - yaw),
                               math.cos(math.atan2(target[1] - cad_xy[1], target[0] - cad_xy[0]) - yaw))
    on_ramps = 6.1 <= cad_xy[0] <= 8.6
    speed = CRUISE_SPEED
    if near_door:
      speed = DOOR_SPEED
    elif on_stairs:
      speed = STAIR_SPEED
    elif on_ramps:
      speed = RAMP_SPEED
    speed = max(TEACHER_MIN_VX, speed * float(np.clip(goal_distance / 0.40, 0.4, 1.0)))
    # Stay inside the terrain-teacher command box, including while the heading is off.
    # A large error used to stop and spin at ±1 rad/s, which those teachers never see.
    vx = float(np.clip(speed * math.cos(heading_error), TEACHER_MIN_VX, TEACHER_MAX_VX))
    vy = float(np.clip(speed * math.sin(heading_error), -TEACHER_MAX_VY, TEACHER_MAX_VY))
    self.target_vx = vx
    if measured_vx is not None:
      # Filter gait oscillations before feeding body-frame speed back to the route follower.
      if self.filtered_vx is None:
        self.filtered_vx = vx  # start at the target to avoid a launch-time jump
      else:
        alpha = 1.0 - math.exp(-dt / SPEED_FILTER_SECONDS)
        self.filtered_vx += alpha * (measured_vx - self.filtered_vx)
      error = vx - self.filtered_vx
      can_boost = abs(heading_error) <= SPEED_PI_MAX_HEADING_ERROR
      if can_boost and error > 0.0 and vx < TEACHER_MAX_VX:
        self.speed_error_integral = min(
          self.speed_error_integral + error * max(dt, 0.0), SPEED_PI_INTEGRAL_LIMIT)
      else:
        self.speed_error_integral = 0.0
      corrected = vx + SPEED_PI_KP * error + SPEED_PI_KI * self.speed_error_integral
      ceiling = min(TEACHER_MAX_VX, vx + SPEED_PI_MAX_BOOST) if can_boost else vx
      vx = float(np.clip(corrected, TEACHER_MIN_VX, ceiling))
    else:
      self.filtered_vx = None
      self.speed_error_integral = 0.0
    target_yaw_rate = float(np.clip(
      TEACHER_HEADING_GAIN * heading_error, -TEACHER_MAX_YAW, TEACHER_MAX_YAW))
    self.target_yaw_rate = target_yaw_rate
    yaw_rate = target_yaw_rate
    if measured_yaw_rate is not None:
      if self.filtered_yaw_rate is None:
        self.filtered_yaw_rate = target_yaw_rate
      else:
        alpha = 1.0 - math.exp(-dt / YAW_RATE_FILTER_SECONDS)
        self.filtered_yaw_rate += alpha * (measured_yaw_rate - self.filtered_yaw_rate)
      corrected = float(np.clip(
        target_yaw_rate + YAW_RATE_KP * (target_yaw_rate - self.filtered_yaw_rate),
        -TEACHER_MAX_YAW, TEACHER_MAX_YAW,
      ))
      # Only keep a correction that eases the heading command toward zero.
      if corrected * target_yaw_rate > 0.0 and abs(corrected) < abs(target_yaw_rate):
        yaw_rate = corrected
    else:
      self.filtered_yaw_rate = None
    fraction = (self.progress_s + (path.length if self.phase == "return" else 0.0)) / (2 * path.length)
    return Command(vx, vy, yaw_rate, cross_track, float(fraction), self.phase, goal_id)

  def _update_simplified(self, cad_xy: np.ndarray, yaw: float, measured_vx: float | None,
                         dt: float, measured_yaw_rate: float | None) -> Command:
    """Walk the current straight leg, or turn in place, but never both."""
    path = self.paths[self.phase]
    self.progress_s, cross_track = path.nearest(cad_xy, self.progress_s)
    segments = self._segment_ends(self.phase)
    while self.segment_index < len(segments) - 1:
      if np.linalg.norm(cad_xy - segments[self.segment_index][1]) > self.radius:
        break
      self.segment_index += 1
      self._turning = False
      self.filtered_vx = None
      self.filtered_yaw_rate = None
    start, end = segments[self.segment_index]
    direction = end - start
    length = float(np.linalg.norm(direction))
    direction = direction / length
    along = float(np.clip(np.dot(cad_xy - start, direction), 0.0, length))
    on_stairs = 2.3 <= cad_xy[0] <= 3.8
    near_door = 9.3 <= cad_xy[0] <= 10.8
    carrot_s = min(length, along + (0.30 if on_stairs or near_door else 0.45))
    carrot = start + direction * carrot_s
    desired = math.atan2(float(carrot[1] - cad_xy[1]), float(carrot[0] - cad_xy[0]))
    heading_error = math.atan2(math.sin(desired - yaw), math.cos(desired - yaw))
    if self._turning:
      self._turning = abs(heading_error) > SIMPLIFIED_TURN_EXIT
    else:
      self._turning = abs(heading_error) > SIMPLIFIED_TURN_ENTER

    goal = self._goals()[self.goal_index]
    if self._turning:
      vx = vy = 0.0
      self.target_vx = 0.0
      self.filtered_vx = None
      target_yaw_rate = float(np.clip(2.0 * heading_error, -1.0, 1.0))
      self.target_yaw_rate = target_yaw_rate
      yaw_rate = target_yaw_rate
      if measured_yaw_rate is not None:
        if self.filtered_yaw_rate is None:
          self.filtered_yaw_rate = target_yaw_rate
        else:
          alpha = 1.0 - math.exp(-dt / YAW_RATE_FILTER_SECONDS)
          self.filtered_yaw_rate += alpha * (measured_yaw_rate - self.filtered_yaw_rate)
        yaw_rate = float(np.clip(
          target_yaw_rate + YAW_RATE_KP * (target_yaw_rate - self.filtered_yaw_rate),
          -1.0, 1.0,
        ))
      else:
        self.filtered_yaw_rate = None
    else:
      self.target_yaw_rate = 0.0
      self.filtered_yaw_rate = None
      yaw_rate = 0.0
      on_ramps = 6.1 <= cad_xy[0] <= 8.6
      speed = CRUISE_SPEED
      if near_door:
        speed = 0.18
      elif on_stairs:
        speed = STAIR_SPEED
      elif on_ramps:
        speed = RAMP_SPEED
      speed *= float(np.clip(np.linalg.norm(end - cad_xy) / 0.40, 0.4, 1.0))
      vx = speed
      self.target_vx = vx
      if measured_vx is not None:
        if self.filtered_vx is None:
          self.filtered_vx = vx
        else:
          alpha = 1.0 - math.exp(-dt / SPEED_FILTER_SECONDS)
          self.filtered_vx += alpha * (measured_vx - self.filtered_vx)
        max_vx = 0.30 if near_door else 0.80
        vx = float(np.clip(vx + SPEED_KP * (vx - self.filtered_vx), 0.0, max_vx))
      else:
        self.filtered_vx = None
      vy = 0.0
    fraction = (self.progress_s + (path.length if self.phase == "return" else 0.0)) / (2 * path.length)
    return Command(vx, vy, yaw_rate, cross_track, float(fraction), self.phase, goal["id"])
