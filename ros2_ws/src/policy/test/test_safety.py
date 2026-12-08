import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from policy import g1, safety

N = 29
UPRIGHT = (1.0, 0.0, 0.0, 0.0)
STILL = np.zeros(N)


def rolled(angle):
    """A pelvis orientation (w, x, y, z) rolled this far from upright, rad."""
    return (np.cos(angle / 2), np.sin(angle / 2), 0.0, 0.0)


def test_joint_ranges_match_the_trained_model():
    model = next(p / 'description' / 'g1' / 'g1_29dof_mjlab.xml' for p in Path(__file__).resolve().parents
                 if (p / 'description' / 'g1' / 'g1_29dof_mjlab.xml').exists())
    ranges = {j.get('name'): tuple(map(float, j.get('range').split()))
              for j in ET.parse(model).getroot().iter('joint') if j.get('range')}
    low, high = g1.joint_ranges()
    assert low == pytest.approx([ranges[name][0] for name in g1.JOINTS])
    assert high == pytest.approx([ranges[name][1] for name in g1.JOINTS])


def test_upper_body_is_the_waist_and_arms():
    names = [g1.JOINTS[i] for i in safety.UPPER]
    assert len(names) == 17 and names[0] == 'waist_yaw_joint' and names[-1] == 'right_wrist_yaw_joint'


def test_targets_inside_their_range_are_untouched():
    standing = g1.default_pose()
    assert np.array_equal(safety.clip_targets(standing), standing)


def test_a_push_off_past_the_range_is_kept():
    # 2026-12-06's healthy walk sent an ankle pitch target 0.44 rad past its upper end (0.5236).
    target = g1.default_pose()
    ankle = g1.JOINTS.index('right_ankle_pitch_joint')
    target[ankle] = 0.5236 + 0.44
    assert safety.clip_targets(target)[ankle] == pytest.approx(0.5236 + 0.44)


def test_runaway_targets_are_cut_to_the_margin():
    # The 2026-12-07 crash sent targets up to 2.8 rad past their range, at the knees and wrists.
    target = g1.default_pose()
    knee, wrist = g1.JOINTS.index('right_knee_joint'), g1.JOINTS.index('left_wrist_yaw_joint')
    target[knee], target[wrist] = 2.8798 + 2.4, -1.61443 - 2.84
    clipped = safety.clip_targets(target)
    assert clipped[knee] == pytest.approx(2.8798 + safety.TARGET_MARGIN)
    assert clipped[wrist] == pytest.approx(-1.61443 - safety.TARGET_MARGIN)
    assert safety.clip_targets(target, margin=0.0)[knee] == pytest.approx(2.8798)


def test_tilt():
    assert safety.tilt(UPRIGHT) == pytest.approx(0.0, abs=1e-9)
    assert safety.tilt(rolled(0.3)) == pytest.approx(0.3)
    assert safety.tilt(rolled(-0.3)) == pytest.approx(0.3)


def test_upright_and_still_is_no_fault():
    assert safety.fault(UPRIGHT, STILL) is None


def test_tilting_past_the_limit_is_a_fault():
    assert safety.fault(rolled(0.45), STILL) is None
    why = safety.fault(rolled(0.55), STILL)
    assert why is not None and 'tipped over' in why and '32°' in why
    assert safety.fault(rolled(0.55), STILL, max_tilt=1.0) is None


def test_a_fast_arm_is_a_fault_but_a_fast_leg_is_not():
    speeds = np.zeros(N)
    speeds[g1.JOINTS.index('left_knee_joint')] = 25.0      # healthy walking reached 20 rad/s at a leg
    assert safety.fault(UPRIGHT, speeds) is None
    speeds[g1.JOINTS.index('right_wrist_roll_joint')] = -16.0
    why = safety.fault(UPRIGHT, speeds)
    assert why is not None and why.startswith('right_wrist_roll_joint moving at 16.0 rad/s')
    assert safety.fault(UPRIGHT, speeds, max_upper_speed=20.0) is None
