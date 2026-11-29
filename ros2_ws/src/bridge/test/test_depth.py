import numpy as np
from std_msgs.msg import Header

from bridge.depth_self_filter import outside_capsules, xyz, xyz_cloud
from bridge.head_camera import DEPTH_RANGE, depth_points


def test_depth_points_centre_and_corner():
    depth = np.full((4, 6), 2.0)
    points = depth_points(depth)
    assert points.shape == (24, 3)
    assert np.allclose(points[:, 2], 2.0)
    # Row 0 is the top of the image: optical y points down, so the top rows have negative y; left columns negative x.
    grid = points.reshape(4, 6, 3)
    assert (grid[0, :, 1] < 0).all() and (grid[-1, :, 1] > 0).all()
    assert (grid[:, 0, 0] < 0).all() and (grid[:, -1, 0] > 0).all()
    # Symmetric about the centre.
    assert np.allclose(grid[0, 0, :2], -grid[-1, -1, :2])


def test_depth_points_drop_out_of_range():
    depth = np.array([[DEPTH_RANGE[0] / 2, 1.0, DEPTH_RANGE[1] * 2]])
    assert len(depth_points(depth)) == 1


def test_depth_noise_grows_with_distance():
    rng = np.random.default_rng(0)
    near = depth_points(np.full((50, 50), 1.0), rng)[:, 2].std()
    far = depth_points(np.full((50, 50), 3.0), rng)[:, 2].std()
    assert 6 < far / near < 12            # sigma grows with z^2: 9 times


def test_capsules():
    points = np.array([[0.0, 0.0, 0.0], [0.5, 0.05, 0.0], [0.5, 0.5, 0.0], [1.15, 0.0, 0.0]])
    keep = outside_capsules(points, [(np.zeros(3), np.array([1.0, 0, 0]), 0.1)])
    assert keep.tolist() == [False, False, True, True]
    ball = outside_capsules(points, [(np.zeros(3), np.zeros(3), 0.1)])
    assert ball.tolist() == [False, True, True, True]


def test_cloud_round_trip():
    points = np.random.default_rng(1).normal(size=(10, 3)).astype(np.float32)
    msg = xyz_cloud(points, Header(frame_id='f'))
    assert msg.width == 10 and msg.header.frame_id == 'f'
    assert np.array_equal(xyz(msg), points)
