"""Route files (navigation/routes/*.yaml): the path the robot walks on the course map, and how fast.

  speed: 0.30            # m/s, the cruise speed
  goal_radius: 0.25      # m: a goal counts as reached once the pelvis is this close
  return: true           # after the end, walk the same path back to the start (default false)
  zones:                 # x bands of the course with their own speed (the course runs along x)
    - {name: stairs, x: [2.3, 3.8], speed: 0.30, lookahead: 0.30}
    - {name: door, x: [9.3, 10.8], speed: 0.18, lookahead: 0.30, max_speed: 0.30}
  waypoints:
    - {id: S, x: 11.0, y: 4.21, kind: start}   # the robot starts here
    - {id: P1, x: 10.8, y: 4.65}               # via (the default): only shapes the path
    - {id: P2, x: 10.1, y: 4.65, smooth: false}  # a via whose corner is kept sharp
    - {id: A1, x: 9.1, y: 4.95, kind: goal}    # walk past within goal_radius, in order
    - {id: E, x: 1.75, y: 3.5, kind: end}      # the last waypoint is the end whatever its kind

The path is the straight lines through the waypoints, with each via's corner rounded off (a curve starting up to
0.25 m before it) unless it has smooth: false. Goals are reached by walking past them; nothing stops and lines up.
Without a start waypoint the path starts wherever the robot is when it starts the route.
A zone's speed replaces the cruise speed while the pelvis is in its x band; lookahead (default LOOKAHEAD) is how far
ahead the robot aims, max_speed (default MAX_SPEED) caps the command when the speed feedback pushes it up, and speed_kp (default
follower.SPEED_KP) is how hard the speed feedback pushes there: more where the robot must not stall, such as just
before the stairs. max_accel (m/s^2, default none) limits how fast the forward command rises in the zone, so a
push builds up smoothly instead of jumping (it can always drop at once). The navigator's own max_speed parameter
caps every zone too.
The frame is the course frame (sim/competition/README.md, the CAD's x and y); x and y are the pelvis's position.

No ROS in here, so it can be tested on its own.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

KINDS = ('start', 'via', 'goal', 'end')
CUTBACK = 0.25       # m, the most a rounded corner starts before its via point
STEP = 0.005         # m between the path's points
LOOKAHEAD = 0.5      # m ahead along the path that the robot aims at, outside zones that set their own
MAX_SPEED = 0.8      # m/s: the most the speed feedback may ask for (the top of the policy's training range)


@dataclass
class Waypoint:
    x: float
    y: float
    kind: str = 'via'
    id: str = ''
    smooth: bool = True

    @property
    def xy(self):
        return np.array([self.x, self.y])


@dataclass
class Zone:
    x: tuple
    speed: float
    lookahead: float = LOOKAHEAD
    max_speed: float = MAX_SPEED
    name: str = ''
    speed_kp: float | None = None   # the speed loop's P gain here; None: follower.SPEED_KP
    max_accel: float | None = None  # m/s^2: how fast the forward command may rise here; None: no limit

    def contains(self, xy):
        return self.x[0] <= xy[0] <= self.x[1]


@dataclass
class Route:
    waypoints: list
    speed: float = 0.30
    name: str = ''
    goal_radius: float = 0.25
    returns: bool = False
    zones: list = field(default_factory=list)

    def zone(self, xy):
        """The zone the pelvis at xy is in, or None."""
        return next((z for z in self.zones if z.contains(xy)), None)

    def with_start(self, xy):
        """This route, starting from xy if it has no start waypoint of its own."""
        if self.waypoints[0].kind == 'start':
            return self
        start = Waypoint(float(xy[0]), float(xy[1]), 'start', 'start')
        return Route([start] + self.waypoints, self.speed, self.name, self.goal_radius, self.returns, self.zones)

    @property
    def end(self):
        """Where the route finishes: its end, or its start if it walks back."""
        return self.waypoints[0] if self.returns else self.waypoints[-1]


def make_waypoint(spec, index):
    kind = spec.get('kind', 'via')
    if kind not in KINDS:
        raise ValueError(f'Waypoint {index}: kind "{kind}" is not one of {", ".join(KINDS)}')
    return Waypoint(float(spec['x']), float(spec['y']), kind, str(spec.get('id', index)), bool(spec.get('smooth', True)))


def make_route(spec, name=''):
    waypoints = [make_waypoint(w, i) for i, w in enumerate(spec['waypoints'])]
    if not waypoints:
        raise ValueError(f'Route "{name}" has no waypoints')
    if any(w.kind == 'start' for w in waypoints[1:]):
        raise ValueError(f'Route "{name}": only the first waypoint can be the start')
    waypoints[-1].kind = 'end'
    zones = [Zone(tuple(map(float, z['x'])), float(z['speed']), float(z.get('lookahead', LOOKAHEAD)),
                  float(z.get('max_speed', MAX_SPEED)), z.get('name', ''),
                  None if z.get('speed_kp') is None else float(z['speed_kp']),
                  None if z.get('max_accel') is None else float(z['max_accel'])) for z in spec.get('zones', [])]
    return Route(waypoints, float(spec.get('speed', 0.30)), name, float(spec.get('goal_radius', 0.25)),
                 bool(spec.get('return', False)), zones)


def load_route(path):
    path = Path(path)
    with open(path) as f:
        return make_route(yaml.safe_load(f), path.stem)


def _line(a, b):
    n = max(2, int(np.ceil(np.linalg.norm(b - a) / STEP)) + 1)
    return np.linspace(a, b, n)


def _corner(before, corner, after):
    """A curve that rounds off the corner, or None if the path barely bends there."""
    into, out = corner - before, after - corner
    into_len, out_len = np.linalg.norm(into), np.linalg.norm(out)
    if np.dot(into / into_len, out / out_len) > 0.995:
        return None
    cutback = min(CUTBACK, 0.25 * into_len, 0.25 * out_len)
    a, b = corner - cutback * into / into_len, corner + cutback * out / out_len
    t = np.linspace(0.0, 1.0, max(6, int(np.ceil(2 * cutback / STEP)) + 1))[:, None]
    return (1 - t) ** 2 * a + 2 * (1 - t) * t * corner + t ** 2 * b   # a quadratic Bezier through a, b


class Path2D:
    """A path as closely spaced points, with each point's distance along it (s). Built by build_path."""

    def __init__(self, xy, waypoints):
        self.xy = xy
        self.s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        # Where along the path each waypoint that isn't a rounded-off via sits.
        self.at = {}
        for w in waypoints:
            i = int(np.argmin(np.linalg.norm(xy - w.xy, axis=1)))
            if np.linalg.norm(xy[i] - w.xy) < 1e-6:
                self.at[w.id] = float(self.s[i])

    @property
    def length(self):
        return float(self.s[-1])

    def point_at(self, s):
        s = float(np.clip(s, 0.0, self.length))
        return np.array([np.interp(s, self.s, self.xy[:, 0]), np.interp(s, self.s, self.xy[:, 1])])

    def nearest(self, xy, progress, window=1.0):
        """The distance along the path of its point nearest xy, searching only from a little behind progress to
        window ahead of it, so the robot can't skip ahead to a later part of the path that passes close by."""
        near = np.flatnonzero((self.s >= progress - 0.1) & (self.s <= progress + window))
        i = int(near[np.argmin(np.linalg.norm(self.xy[near] - xy, axis=1))])
        return max(progress, float(self.s[i])), float(np.linalg.norm(self.xy[i] - xy))

    def reversed(self, waypoints):
        return Path2D(self.xy[::-1].copy(), waypoints)


def build_path(route):
    """The path through the route's waypoints (it must have a start), with the vias' corners rounded off."""
    points = route.waypoints
    if len(points) < 2:
        raise ValueError(f'Route "{route.name}" needs at least two points, start included')
    xy = [points[0].xy]
    for i in range(1, len(points)):
        curve = None
        if i < len(points) - 1 and points[i].kind == 'via' and points[i].smooth:
            curve = _corner(points[i - 1].xy, points[i].xy, points[i + 1].xy)
        end = curve[0] if curve is not None else points[i].xy
        xy.extend(_line(xy[-1], end)[1:])
        if curve is not None:
            xy.extend(curve[1:])
    xy = np.asarray(xy)
    keep = np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-9]
    return Path2D(xy[keep], points)


def clearance(path, heights, x0, y0, res, too_tall=0.55):
    """m from each of the path's points to the nearest wall or fixture on the course's height grid.

    Something too_tall (m) above the main floor is an obstacle, except on the stairs and landing, which are that high
    but walked on. The inside of the course (x 1.22-12.19, y 3.0-5.42) bounds it. The same test as Kartik's mjlab
    route check (training/evaluation/route.py on kartik/rpl).
    """
    from scipy.ndimage import distance_transform_edt
    x = x0 + np.arange(heights.shape[0])[:, None] * res
    y = y0 + np.arange(heights.shape[1])[None, :] * res
    stairs = (2.42 <= x) & (x <= 3.72) & (4.62 <= y) & (y <= 5.27)
    landing = (1.22 <= x) & (x <= 2.44) & (3.02 <= y) & (y <= 5.32)
    inside = (1.22 <= x) & (x <= 12.19) & (3.00 <= y) & (y <= 5.42)
    blocked = ~inside | ((heights > too_tall) & ~(stairs | landing))
    free = distance_transform_edt(~blocked) * res
    i = np.rint((path.xy[:, 0] - x0) / res).astype(int)
    j = np.rint((path.xy[:, 1] - y0) / res).astype(int)
    return free[i, j]
