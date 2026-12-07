"""Layout of /height_scan versus the student policy's [33, 21] map.

ROS publishes the 693 values with the 21 rows ACROSS the heading as the outer loop and the 33 points
ALONG it as the inner loop (see scan.py: scan[0] is back right, scan[1] is 5 cm ahead of it, scan[33]
is 5 cm to its left). The student's CNN reads a [33 along, 21 across] grid; training builds it with
    scan.reshape(-1, 21, 33).transpose(1, 2)
(training/evaluation/student_course.py, clean_student_height_scan on kartik/rpl).

These tests pin both orders down, so an FPM adapter can't silently flip or mirror the map.
Run from ros2_ws/src/perception/height_scan:  python3 -m pytest test/test_scan_layout.py -q
"""
import numpy as np

from height_scan.scan import FORWARD, N_ACROSS, N_ALONG, OFFSETS, RESOLUTION, SIZE


def ros_to_student(scan):
    """One /height_scan message (693 values, ROS order) -> the student's (33, 21) [along, across] grid."""
    return np.asarray(scan).reshape(N_ACROSS, N_ALONG).T


def test_sizes():
    assert (N_ALONG, N_ACROSS) == (33, 21)
    assert len(OFFSETS) == 693


def test_ros_order_along_is_the_inner_loop():
    assert np.allclose(OFFSETS[1] - OFFSETS[0], (RESOLUTION, 0.0))        # next point: 5 cm ahead
    assert np.allclose(OFFSETS[N_ALONG] - OFFSETS[0], (0.0, RESOLUTION))  # next row: 5 cm to the left


def test_first_point_is_back_right():
    assert np.allclose(OFFSETS[0], (FORWARD - SIZE[0] / 2, -SIZE[1] / 2))  # 0.5 m behind, 0.5 m right


def test_adapter_matches_the_training_transpose():
    scan = np.arange(693, dtype=float)
    training = scan[None].reshape(-1, 21, 33).transpose(0, 2, 1)[0]      # training's line, batch of one
    assert np.array_equal(ros_to_student(scan), training)


def test_a_single_bump_lands_in_the_right_cell():
    # A box 0.5 m ahead of the pelvis and 0.3 m to its left.
    target = np.array([0.5, 0.3])
    k = int(np.argmin(np.linalg.norm(OFFSETS - target, axis=1)))
    assert np.allclose(OFFSETS[k], target)
    scan = np.zeros(693)
    scan[k] = 1.0
    along, across = np.argwhere(ros_to_student(scan) == 1.0)[0]
    assert along == round((0.5 - (FORWARD - SIZE[0] / 2)) / RESOLUTION)  # (0.5 + 0.5) / 0.05 = 20
    assert across == round((0.3 + SIZE[1] / 2) / RESOLUTION)             # (0.3 + 0.5) / 0.05 = 16
