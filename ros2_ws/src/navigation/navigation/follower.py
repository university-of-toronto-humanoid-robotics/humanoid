"""Turns a route and the robot's pose and speed into a velocity command (vx, vy, wz), the way walk_controller takes
/cmd_vel. A port of Kartik's mjlab route follower (training/evaluation/route.py on kartik/rpl), the one that walked
the walking policy through the whole course in mjlab, with an integral term added to its speed loop.

How it steers: it keeps track of how far along the path the robot is, aims at a point LOOKAHEAD further on, and turns
toward it (TURN_GAIN per rad of heading error). It walks toward the aim point: forward for the part ahead, sideways
for the part off to the side. If the aim point is more than FACING off the robot's heading, it stops and turns on the
spot first. Near the next goal it slows down a little, but it walks past goals without stopping.

How it holds its speed: the policy doesn't do exactly what it is asked. At the foot of the stairs it may march in
place while asked for 0.3 m/s, and it drifts in yaw. So the follower compares what it asked for with what the robot
actually does (measured speed and turn rate, smoothed over FILTER_S), and adds SPEED_KP (TURN_KP) times the
shortfall to the command; one going too fast is asked for less.
The speed loop is a PI controller: it also adds SPEED_KI times the shortfall summed over time. With the P part alone
a stalled robot is asked for a fixed 1.8 times the speed, which in our sim is often not enough to get it up the first
step; the I part keeps raising the command for as long as the robot stays behind, up to the zone's max_speed (in
about 3 s from a full stall at 0.3 m/s). Two guards against windup: the sum stops growing once the
command is at the cap, and it drains over DRAIN_S once the robot keeps up, so it doesn't charge on after breaking
free.
Safety: a time step counts for at most MAX_DT (a pause in updates, such as a lost pose, can't wind the I term up),
reset_feedback() starts the loop over (the navigator calls it when the pose is lost), max_speed caps every forward
command whatever the zone or the loop asks for, and speed_feedback=False turns the loop off: the command is then just
the target.

States: following (the way out), returning (walking back, for routes with return: true), arrived.

No ROS in here, so it can be tested on its own.
"""
import numpy as np

from navigation.route import LOOKAHEAD, MAX_SPEED, build_path

TURN_GAIN = 2.0      # rad/s of turn per rad of heading error
MAX_TURN = 0.5       # rad/s: walk_controller cuts turns to this anyway (the policies' COMMAND_RANGE); Kartik's: 1.0
FACING = 0.65        # rad: with the aim point further round than this, the robot turns on the spot first
MAX_SIDE = 0.3       # m/s of sidestep
SLOW_NEAR = 0.40     # m from the next goal inside which the robot slows down ...
SLOWEST = 0.4        # ... to at most this share of the speed
SPEED_KP = 0.8       # extra m/s of command per m/s the robot walks slower than asked (a zone's speed_kp overrides)
SPEED_KI = 0.3       # extra m/s of command per m of distance it has fallen behind (the shortfall summed over time)
DRAIN_S = 0.3        # s: once the robot keeps up, the summed shortfall drains away this fast
KEEPING_UP = 0.05    # m/s: a robot this close to the speed asked for keeps up (the smoothed speed only creeps up)
TURN_KP = 0.8        # the same for the turn rate
FILTER_S = 0.30      # s: the measured speed and turn rate are smoothed this much (the gait sways)
MAX_DT = 0.2         # s: the most a single update counts for


def wrap(angle):
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


class Smoothed:
    """A measurement smoothed over FILTER_S, starting at a given value."""

    def __init__(self, start):
        self.value = start

    def update(self, measured, dt):
        self.value += (1.0 - np.exp(-dt / FILTER_S)) * (measured - self.value)


class Follower:

    def __init__(self, route, start_xy, max_speed=None, speed_feedback=True):
        """max_speed (m/s): a ceiling on every forward command, below the zones' own; None for none."""
        self.max_speed = max_speed
        self.speed_feedback = speed_feedback
        self.route = route.with_start(start_xy)
        out = build_path(self.route)
        self.paths = {'following': out, 'returning': out.reversed(self.route.waypoints)}
        self.state = 'following'
        self.goal_index = 0
        self.progress_s = 0.0
        self.last_t = None
        self.speed = self.turn = None   # the smoothed measurements, while they are being used
        self.behind = 0.0               # m: the speed shortfall summed over time (the I term's state)
        self.target_vx = self.target_wz = 0.0   # what the route asks for, before the speed feedback
        self.last_vx = 0.0              # the last forward command, for a zone's max_accel

    @property
    def done(self):
        return self.state == 'arrived'

    @property
    def path(self):
        return self.paths.get(self.state, self.paths['following'])

    def goals(self):
        """The goals of the current leg in order: on the way out, the goals then the end; on the way back, the goals
        in reverse, then the start."""
        points = self.route.waypoints
        if self.state == 'following':
            return [p for p in points[1:] if p.kind in ('goal', 'end')]
        return [p for p in reversed(points[:-1]) if p.kind in ('goal', 'start')]

    @property
    def next_goal(self):
        goals = self.goals() if not self.done else []
        return goals[self.goal_index] if self.goal_index < len(goals) else None

    @property
    def progress(self):
        goal = self.next_goal
        return f'next {goal.id}' if goal else 'done'

    def update(self, t, xy, yaw, measured_vx=None, measured_wz=None):
        """The command at time t (s), for the pelvis at xy (m, course frame) facing yaw (rad), walking forward at
        measured_vx (m/s, its own frame) and turning at measured_wz (rad/s). Without the measurements there is no
        speed feedback."""
        xy = np.asarray(xy, dtype=float)
        dt = 0.0 if self.last_t is None else min(max(t - self.last_t, 0.0), MAX_DT)
        self.last_t = t
        if self.done:
            return np.zeros(3)

        # Goals reached (walked past within the radius); after the last one, back or done.
        while self.next_goal is not None and np.linalg.norm(xy - self.next_goal.xy) <= self.route.goal_radius:
            self.goal_index += 1
        if self.next_goal is None:
            if self.state == 'following' and self.route.returns:
                self.state, self.goal_index, self.progress_s = 'returning', 0, 0.0
                self.speed = self.turn = None
                self.behind = 0.0
            else:
                self.state = 'arrived'
                self.target_vx = self.target_wz = 0.0
                return np.zeros(3)

        # Aim LOOKAHEAD further along the path, but not past the next goal.
        goal, path, zone = self.next_goal, self.path, self.route.zone(xy)
        self.progress_s, _ = path.nearest(xy, self.progress_s)
        lookahead = zone.lookahead if zone else LOOKAHEAD
        aim = path.point_at(min(self.progress_s + lookahead, path.at.get(goal.id, path.length)))
        error = wrap(np.arctan2(aim[1] - xy[1], aim[0] - xy[0]) - yaw)

        speed = zone.speed if zone else self.route.speed
        speed *= float(np.clip(np.linalg.norm(goal.xy - xy) / SLOW_NEAR, SLOWEST, 1.0))
        if abs(error) > FACING:
            vx = vy = 0.0
        else:
            vx = float(np.clip(speed * np.cos(error), 0.0, 1.0))
            vy = float(np.clip(speed * np.sin(error), -MAX_SIDE, MAX_SIDE))
        wz = float(np.clip(TURN_GAIN * error, -MAX_TURN, MAX_TURN))
        self.target_vx, self.target_wz = vx, wz

        if not self.speed_feedback:
            measured_vx = measured_wz = None
        # Speed feedback: ask for more the further the robot falls behind what it was asked for.
        if vx > 0 and measured_vx is not None:
            if self.speed is None:
                self.speed = Smoothed(vx)   # start at the target: no jump at the start
            else:
                self.speed.update(measured_vx, dt)
            shortfall = vx - self.speed.value
            if shortfall > KEEPING_UP:
                self.behind += shortfall * dt
            else:
                self.behind *= np.exp(-dt / DRAIN_S)
            cap = self.cap(zone)
            kp = zone.speed_kp if zone and zone.speed_kp is not None else SPEED_KP
            command = vx + kp * shortfall + SPEED_KI * self.behind
            if command > cap:   # at the cap: hold the sum where it just reaches it
                self.behind = max(0.0, (cap - vx - kp * shortfall) / SPEED_KI)
            vx = float(np.clip(command, 0.0, cap))
        else:
            self.speed, self.behind = None, 0.0
        vx = min(vx, self.cap(zone))
        if zone and zone.max_accel is not None:
            vx = min(vx, self.last_vx + zone.max_accel * dt)
        self.last_vx = vx
        if measured_wz is not None:
            if self.turn is None:
                self.turn = Smoothed(wz)
            else:
                self.turn.update(measured_wz, dt)
            shortfall = wz - self.turn.value
            wz = float(np.clip(wz + TURN_KP * shortfall, -MAX_TURN, MAX_TURN))
        else:
            self.turn = None
        return np.array([vx, vy, wz])

    def cap(self, zone):
        """The most the forward command may be: the zone's max_speed (or MAX_SPEED), and at most max_speed."""
        cap = zone.max_speed if zone else MAX_SPEED
        return cap if self.max_speed is None else min(cap, self.max_speed)

    def reset_feedback(self):
        """Start the speed loop over, from the plain target: after a pause, such as a lost pose."""
        self.speed = self.turn = None
        self.behind = 0.0
        self.last_t = None
