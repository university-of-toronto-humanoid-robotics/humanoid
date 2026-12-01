"""What the operator console knows and shows: freshness lights, warning banners, the declared autonomy level, the
trial timer and the event log. Pure logic, no Qt and no ROS, so it can be tested. operator_console.py feeds it
from ROS and draws it.

Freshness is judged by when a message arrives here, on the operator's computer, never by its timestamp, so it
works even if this computer's clock and the robot's differ.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

LINK_TIMEOUT = 1.0        # s without robot status before the link counts as lost
CAMERA_TIMEOUT = 0.5      # s without a camera frame before the video counts as frozen
CONTROLLER_TIMEOUT = 0.5  # s without the controller (/joy) before it counts as gone
POSE_TIMEOUT = 3.0        # s without the localizer's pose: it matches only ~2 times a second (fewer in a slow sim)
                          # and FAST-LIO carries the pose in between; a real loss shows as NAVIGATOR lost
INPUT_RECENT = 1.0        # s after a non-zero operator command during which the operator counts as driving
FALLEN_TILT = 45.0        # degrees
STARTUP_GRACE = 2.0       # s after start before warnings are logged (the banners show at once)

LEVELS = ('teleop', 'supervised', 'full')
NAV_DRIVING = ('following', 'aligning', 'waiting')  # navigator states in which it is sending /cmd_vel

OK, WARN, BAD, OFF = 'ok', 'warn', 'bad', 'off'


@dataclass
class Event:
    wall: float     # time.time(), for the log file
    text: str
    level: str      # 'info', 'warn' or 'alert'


@dataclass
class ConsoleState:
    clock: callable = time.monotonic
    wall_clock: callable = time.time

    # When each source last arrived (clock()), None if never.
    frame_at: float | None = None
    status_at: float | None = None
    joy_at: float | None = None
    pose_at: float | None = None
    operator_moved_at: float | None = None

    velocity: tuple = (0.0, 0.0, 0.0)
    tilt: float = 0.0
    command: tuple = (0.0, 0.0, 0.0)
    controller: str | None = None    # walk_controller's state
    policy: str | None = None        # walk_controller's active policy, once it reports one
    navigator: str | None = None     # the navigator's state
    input_state: str | None = None   # gamepad_teleop: LOCKED / DRIVING / NO CONTROLLER
    declared: str = 'teleop'

    trial_started_at: float | None = None   # clock() when the timer last started, None while stopped
    trial_banked: float = 0.0               # s counted before the last start

    started_at: float | None = None
    events: list = field(default_factory=list)
    _flags: dict = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    # --- inputs ---

    def on_frame(self):
        self.frame_at = self.clock()

    def on_status(self, velocity=None, tilt=None):
        self.status_at = self.clock()
        if velocity is not None:
            self.velocity = velocity
        if tilt is not None:
            self.tilt = tilt

    def on_joy(self):
        self.joy_at = self.clock()

    def on_pose(self):
        self.pose_at = self.clock()

    def on_command(self, command):
        """The operator's own /cmd_vel/teleop, as sent from this computer."""
        self.command = command
        if any(v != 0.0 for v in command):
            self.operator_moved_at = self.clock()

    def on_controller(self, state):
        if state != self.controller:
            level = 'alert' if state == 'damp' else 'info'
            self.log(f'walk_controller: {state}', level)
        self.controller = state

    def on_policy(self, policy):
        if policy != self.policy:
            self.log(f'policy: {policy}')
        self.policy = policy

    def on_navigator(self, state):
        if state != self.navigator:
            self.log(f'navigator: {state}', 'warn' if state in ('lost', 'stopped') else 'info')
        self.navigator = state

    def on_input_state(self, note):
        self.input_state = note

    def declare(self, level):
        if level not in LEVELS:
            raise ValueError(f'unknown autonomy level "{level}"')
        if level != self.declared:
            self.log(f'declared autonomy: {level.upper()}', 'warn')
        self.declared = level

    # --- trial timer ---

    def trial_start(self):
        if self.trial_started_at is None:
            self.trial_started_at = self.clock()
            self.log('trial timer started')

    def trial_pause(self):
        if self.trial_started_at is not None:
            self.trial_banked += self.clock() - self.trial_started_at
            self.trial_started_at = None
            self.log(f'trial timer paused at {format_time(self.trial_banked)}')

    def trial_reset(self):
        self.trial_started_at, self.trial_banked = None, 0.0
        self.log('trial timer reset')

    def trial_elapsed(self):
        running = 0.0 if self.trial_started_at is None else self.clock() - self.trial_started_at
        return self.trial_banked + running

    # --- what to show ---

    def age(self, at):
        return None if at is None else self.clock() - at

    def fresh(self, at, timeout):
        age = self.age(at)
        return age is not None and age <= timeout

    def lights(self):
        """name -> (OK / WARN / BAD / OFF, short detail). OFF: never seen (not running, or not on this course)."""
        def light(at, timeout, ok_detail):
            if at is None:
                return OFF, 'not seen'
            age = self.age(at)
            return (OK, ok_detail) if age <= timeout else (BAD, f'{age:.1f} s ago')

        nav = self.navigator
        nav_light = (OFF, 'not running') if nav is None else \
            (BAD, nav) if nav == 'lost' else (WARN, nav) if nav == 'stopped' else (OK, nav)
        ctrl = self.controller
        ctrl_light = (OFF, 'not running') if ctrl is None else \
            (BAD, ctrl) if ctrl == 'damp' else (OK, ctrl) if ctrl == 'walk' else (WARN, ctrl)
        if not self.fresh(self.status_at, LINK_TIMEOUT):
            # The link is down: these are only the last states heard, maybe no longer true.
            if nav is not None:
                nav_light = (WARN, f'last: {nav}')
            if ctrl is not None:
                ctrl_light = (WARN, f'last: {ctrl}')
        return {
            'ROBOT': light(self.status_at, LINK_TIMEOUT, 'link ok'),
            'CAMERA': light(self.frame_at, CAMERA_TIMEOUT, 'live'),
            'CONTROLLER': light(self.joy_at, CONTROLLER_TIMEOUT, self.input_state or 'connected'),
            'LOCALIZER': light(self.pose_at, POSE_TIMEOUT, 'located'),
            'NAVIGATOR': nav_light,
            'WALKING': ctrl_light,
        }

    def operator_driving(self):
        return self.fresh(self.operator_moved_at, INPUT_RECENT)

    def banners(self):
        """The warnings to show over the camera, most serious first: [(text, 'alert' or 'warn')]."""
        out = []
        if not self.fresh(self.status_at, LINK_TIMEOUT):
            out.append(('ROBOT LINK LOST', 'alert'))
        elif self.tilt > FALLEN_TILT:
            out.append(('FALLEN', 'alert'))
        if self.controller == 'damp':
            out.append(('MOTORS LIMP (damp)', 'alert'))
        elif self.controller == 'recover':
            out.append(('RECOVERING', 'warn'))
        if not self.fresh(self.frame_at, CAMERA_TIMEOUT):
            out.append(('CAMERA STALE: the image is not live', 'alert'))
        if self.navigator == 'lost':
            out.append(('NAVIGATOR LOST: localization stopped', 'warn'))
        if self.declared == 'full' and self.operator_driving():
            out.append(('OPERATOR INPUT during FULL autonomy', 'warn'))
        if self.declared == 'teleop' and self.navigator in NAV_DRIVING:
            out.append(('Navigator is driving: declare SUPERVISED?', 'warn'))
        if self.declared in ('supervised', 'full') and self.operator_driving() and self.navigator not in NAV_DRIVING:
            out.append(('Operator is driving: declare TELEOP?', 'warn'))
        return out

    def update(self):
        """Call regularly: logs each warning once when it starts and once when it clears."""
        if self.started_at is None:
            self.started_at = self.clock()
        if self.clock() - self.started_at < STARTUP_GRACE:
            return   # nothing has had time to arrive yet
        active = {text for text, _ in self.banners()}
        for text, level in self.banners():
            if not self._flags.get(text):
                self.log(text, level)
            self._flags[text] = True
        for text, was in list(self._flags.items()):
            if was and text not in active:
                self._flags[text] = False
                self.log(f'cleared: {text}')

    # --- event log ---

    def log(self, text, level='info'):
        with self._lock:
            self.events.append(Event(self.wall_clock(), text, level))

    def take_events(self, since=0):
        """Events from index `since` on, and the index to pass next time."""
        with self._lock:
            return self.events[since:], len(self.events)


def format_time(seconds):
    seconds = max(0, int(seconds))
    return f'{seconds // 60:02d}:{seconds % 60:02d}'
