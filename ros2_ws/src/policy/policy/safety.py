"""The limits walk_controller puts on what it sends the motors, and on how far the robot may go before it goes limp.

No ROS in here, so it can be tested on its own. The numbers come from the recordings of 2026-12-06 and 2026-12-07
(bags/testing_day/analysis on the test laptop):
  - No healthy run reaches them. Yesterday's 5-minute flat walk peaked at 5° of tilt, 3.6 rad/s at a waist or arm
    joint, and a target 0.44 rad past a joint's range (an ankle pitch, pushing off).
  - The 2026-12-07 crash (g1_open_heightmap 10992, started at 27° of tilt) reached 59°, 26 rad/s at the arms, and
    targets up to 2.8 rad past a joint's range. With these limits it goes limp 0.1 s after the policy starts instead
    of 1.9 s.
Leg speed is not a fault: healthy walking reached 20 rad/s, close to the crash's 27.
"""
import re

import numpy as np

from policy import g1
from policy.walk_policy import gravity_in_body

MAX_TILT = 0.5            # rad (29°) of pelvis tilt from upright before going limp
# On the stairs student: it leans 30-36° climbing healthily (course sim, 2026-12-08), so at 29° it went limp on
# every climb (0/6 reached the landing); at 40° 4/6 did, and both that didn't were real falls.
STAIRS_MAX_TILT = 0.7     # rad (40°)
MAX_UPPER_SPEED = 15.0    # rad/s at any waist or arm joint before going limp
TARGET_MARGIN = 0.5       # rad a position target may go past its joint's range

# The waist and arms: every joint but the hips, knees and ankles.
UPPER = np.array([i for i, name in enumerate(g1.JOINTS) if not re.match(r'(left|right)_(hip|knee|ankle)_', name)])
_LOW, _HIGH = g1.joint_ranges()


def clip_targets(target, margin=TARGET_MARGIN):
    """The position targets, each kept within margin of its joint's range.

    A target a little past the range is how a policy asks for more torque near the end of a joint's travel, and the
    sim never clipped it, so the margin leaves healthy walking as it was.
    """
    return np.clip(target, _LOW - margin, _HIGH + margin)


def tilt(quat_wxyz):
    """The pelvis's angle from upright, rad."""
    return float(np.arccos(np.clip(-gravity_in_body(quat_wxyz)[2], -1.0, 1.0)))


def fault(quat_wxyz, joint_vel, max_tilt=MAX_TILT, max_upper_speed=MAX_UPPER_SPEED):
    """Why the robot must go limp now, or None if it may carry on.

    quat_wxyz: the pelvis IMU's orientation. joint_vel: the 29 joints' speeds in g1.JOINTS order, rad/s.
    """
    angle = tilt(quat_wxyz)
    if angle > max_tilt:
        return f'the robot tipped over: {np.degrees(angle):.0f}° from upright (limit {np.degrees(max_tilt):.0f}°)'
    speeds = np.abs(np.asarray(joint_vel, dtype=float)[UPPER])
    fastest = int(np.argmax(speeds))
    if speeds[fastest] > max_upper_speed:
        return (f'{g1.JOINTS[UPPER[fastest]]} moving at {speeds[fastest]:.1f} rad/s '
                f'(limit {max_upper_speed:.0f} rad/s)')
    return None
