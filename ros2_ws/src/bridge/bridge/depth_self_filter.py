"""Removes the robot's own body from the head camera's depth cloud before elevation mapping.

The D435i looks down and ahead (47.6 deg below level), so it sees the hands, forearms, knees and feet. Elevation
mapping would add them to the terrain. self_filter's trick for the LiDAR (drop everything within 0.6 m of the
torso's axis) would throw away the ground near the feet, which is what the camera is there for. So this one drops
only the points near the robot's limbs: each limb is a capsule (a line between two link frames, with a radius)
placed by TF at the cloud's time, which robot_state_publisher keeps up to date from the joint states.

In:  /g1/head_camera/depth/color/points  PointCloud2 (x, y, z first), from realsense2_camera or the sim
     TF: the cloud's frame -> each link in CAPSULES
Out: /depth_self_filtered                PointCloud2 x, y, z, still in the camera's frame (elevation mapping's
                                         noise model is in the sensor frame), without the robot and without
                                         points farther than max_range
If a link's transform is missing, the cloud is dropped rather than mapped with the robot in it.
"""
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.duration import Duration
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, PointField
from tf2_ros import Buffer, TransformException, TransformListener

# (link, link, radius m): the parts of the robot the head camera can see. A capsule with the same link twice is a
# ball. Radii are the limb's half-width plus a few cm for TF lag while it swings.
CAPSULES = []
for side in ('left', 'right'):
    CAPSULES += [
        (f'{side}_shoulder_yaw_link', f'{side}_elbow_link', 0.08),
        (f'{side}_elbow_link', f'{side}_wrist_yaw_link', 0.08),
        (f'{side}_wrist_yaw_link', f'{side}_rubber_hand', 0.09),
        (f'{side}_rubber_hand', f'{side}_rubber_hand', 0.12),        # the hand and fingers beyond its frame
        (f'{side}_hip_pitch_link', f'{side}_knee_link', 0.10),
        (f'{side}_knee_link', f'{side}_ankle_roll_link', 0.09),
        (f'{side}_ankle_roll_link', f'{side}_ankle_roll_link', 0.17),  # the foot: 0.2 m long around the ankle
    ]


def xyz(msg):
    """A PointCloud2's x, y, z (float32 fields) as an (N, 3) array, whatever else its points carry."""
    offset = {f.name: f.offset for f in msg.fields}
    raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(-1, msg.point_step)
    return np.column_stack([raw[:, offset[c]:offset[c] + 4].copy().view(np.float32)[:, 0] for c in 'xyz'])


def xyz_cloud(points, header):
    """A PointCloud2 of float32 x, y, z."""
    fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate('xyz')]
    points = np.ascontiguousarray(points, dtype=np.float32)
    return PointCloud2(header=header, height=1, width=len(points), fields=fields, is_bigendian=False,
                       point_step=12, row_step=12 * len(points), data=points.tobytes(), is_dense=True)


def outside_capsules(points, segments):
    """Which points are outside every capsule. segments: [(a, b, radius)], a and b (3,) in the points' frame."""
    keep = np.ones(len(points), dtype=bool)
    for a, b, radius in segments:
        ab = b - a
        length2 = float(ab @ ab)
        t = np.clip((points - a) @ ab / length2, 0.0, 1.0) if length2 > 0 else np.zeros(len(points))
        nearest = a + t[:, None] * ab
        keep &= np.sum((points - nearest) ** 2, axis=1) >= radius * radius
    return keep


class DepthSelfFilter(Node):

    def __init__(self):
        super().__init__('depth_self_filter')
        self.max_range = self.declare_parameter('max_range', 3.5).value   # m: farther, the D435i's noise grows
        self.tf = Buffer()
        # Its own thread, so a lookup can wait for the limbs' poses at the cloud's time.
        self.tf_listener = TransformListener(self.tf, self, spin_thread=True)
        self.pub = self.create_publisher(PointCloud2, '/depth_self_filtered', 10)
        self.create_subscription(PointCloud2, '/g1/head_camera/depth/color/points', self.on_cloud,
                                 qos_profile_sensor_data)

    def origin(self, frame, link, stamp):
        # The limbs where they were when the cloud was taken: a swinging foot moves several cm in a TF update.
        t = self.tf.lookup_transform(frame, link, Time.from_msg(stamp), Duration(seconds=0.1)).transform.translation
        return np.array([t.x, t.y, t.z])

    def on_cloud(self, msg):
        points = xyz(msg)
        points = points[np.isfinite(points).all(axis=1)]
        points = points[np.sum(points.astype(np.float64) ** 2, axis=1) <= self.max_range ** 2]
        try:
            frame, stamp = msg.header.frame_id, msg.header.stamp
            segments = [(self.origin(frame, a, stamp), self.origin(frame, b, stamp), r) for a, b, r in CAPSULES]
        except TransformException as error:
            self.get_logger().warn(f'Dropping the depth cloud: no robot pose to filter it with ({error})',
                                   throttle_duration_sec=5.0)
            return
        points = points[outside_capsules(points.astype(np.float64), segments)]
        self.pub.publish(xyz_cloud(points, msg.header))


def main():
    rclpy.init()
    try:
        rclpy.spin(DepthSelfFilter())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass  # ros2 launch can send a second SIGINT, so don't start any cleanup that it could interrupt
