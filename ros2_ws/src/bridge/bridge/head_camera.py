"""The G1's head camera (the D435i) for mujoco_g1_walk_sim: the operator's first-person view (color) and the
depth point cloud that elevation mapping adds to the LiDAR's.

Out: /g1/head_camera/color/image_raw    sensor_msgs/Image, rgb8
     /g1/head_camera/color/camera_info  sensor_msgs/CameraInfo, a pinhole model of the same image
     /g1/head_camera/depth/color/points sensor_msgs/PointCloud2 (x, y, z), in head_camera_depth_optical_frame
     TF d435_link -> head_camera_link -> head_camera_color_optical_frame and head_camera_depth_optical_frame
        (static); the images' frames are optical ones: z forward, x right, y down

Depth is what the robot's driver gives with depth 424 x 240, its decimation filter (half that: 212 x 120) and the
point cloud on: the D435i's 87 x 58 degree depth view, with noise growing with the square of the distance (DEPTH_NOISE)
and nothing past DEPTH_RANGE. It shows everything the camera sees, the robot's own hands and feet included, as on
the robot: bridge's depth_self_filter removes them.

Topics and frames are the ones Intel's driver publishes on the robot, run as
  ros2 launch realsense2_camera rs_launch.py camera_namespace:=g1 camera_name:=head_camera
so the operator side is the same in sim and on the robot. There, the driver publishes head_camera_link ->
head_camera_color_optical_frame itself, and only d435_link -> head_camera_link has to be added. The camera sits
where the URDF's d435_link is (description/g1/g1_29dof_rev_1_0.urdf: d435_joint), so anything placed with TF (the
map, a path) lines up with the image. bringup's g1.launch.py adds the compressed stream that the driver would
(image_raw/compressed), for an operator station on Wi-Fi. Rendering uses MUJOCO_GL's backend: egl in the Linux
container (the GPU, no window), glfw elsewhere. If it can't start (no display, no GPU, CI), the sim runs on
without a camera.
"""
import math

import mujoco
import numpy as np

from bridge.depth_self_filter import xyz_cloud

NAME = 'head_camera'
POS = (0.0576235, 0.01753, 0.42987)   # in torso_link, from the URDF's d435_joint
PITCH = 0.8307767239493009            # rad below level, from the same joint
FOVY = 42.0                           # degrees: the D435i color camera is 69 x 42
WIDTH, HEIGHT = 640, 360
LINK = 'head_camera_link'
FRAME = 'head_camera_color_optical_frame'
TOPIC = '/g1/head_camera/color'

DEPTH_NAME = 'head_depth'
DEPTH_FOVY = 58.0                     # degrees: the D435i depth view is 87 x 58 (at 16:9 this gives 89 wide)
DEPTH_WIDTH, DEPTH_HEIGHT = 212, 120  # the driver's 424 x 240 after its decimation filter
DEPTH_RANGE = (0.3, 6.0)              # m: the D435i reads nothing nearer than about 0.3 m; farther is the map's edge
DEPTH_NOISE = 0.005                   # depth error sigma = DEPTH_NOISE * z^2 (m): 2 cm at 2 m, the D435i's spec
DEPTH_FRAME = 'head_camera_depth_optical_frame'
DEPTH_TOPIC = '/g1/head_camera/depth/color/points'


def add_to_spec(spec):
    """Add the camera to torso_link. MuJoCo cameras look along their -z, with +x right and +y up."""
    right, up = (0.0, -1.0, 0.0), (math.sin(PITCH), 0.0, math.cos(PITCH))
    back = (-math.cos(PITCH), 0.0, math.sin(PITCH))
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.array([right, up, back]).T.flatten())
    spec.body('torso_link').add_camera(name=NAME, pos=POS, quat=quat, fovy=FOVY)
    spec.body('torso_link').add_camera(name=DEPTH_NAME, pos=POS, quat=quat, fovy=DEPTH_FOVY)


def intrinsics(width=WIDTH, height=HEIGHT, fovy=FOVY):
    """(fx, fy, cx, cy) of the rendered image: square pixels, centred."""
    f = (height / 2.0) / math.tan(math.radians(fovy) / 2.0)
    return f, f, width / 2.0, height / 2.0


def depth_points(depth, rng=None):
    """The (N, 3) points of a depth image (m along the view, row 0 at the top) in the optical frame, without the
    pixels outside DEPTH_RANGE, and with the depth noise if rng is given."""
    height, width = depth.shape
    fx, fy, cx, cy = intrinsics(width, height, DEPTH_FOVY)
    v, u = np.mgrid[0:height, 0:width]
    z = depth.astype(np.float64)
    keep = (z > DEPTH_RANGE[0]) & (z < DEPTH_RANGE[1])
    u, v, z = u[keep] + 0.5, v[keep] + 0.5, z[keep]
    if rng is not None:
        z = z + rng.normal(0.0, 1.0, z.shape) * DEPTH_NOISE * z * z
    return np.column_stack([(u - cx) * z / fx, (v - cy) * z / fy, z]).astype(np.float32)


class HeadCamera:
    """Renders the head camera and publishes it.

    Call start(), render() and render_depth() from the physics thread, and start() before the MuJoCo viewer opens:
    an EGL context can't be made once the viewer's GLFW one exists.
    """

    def __init__(self, node, model, seed=0):
        from sensor_msgs.msg import CameraInfo, Image
        from tf2_ros import StaticTransformBroadcaster
        from geometry_msgs.msg import TransformStamped

        self.node, self.model = node, model
        self.Image = Image
        self.renderer = self.depth_renderer = None
        self.rng = np.random.default_rng(seed)
        self.image_pub = node.create_publisher(Image, f'{TOPIC}/image_raw', 2)
        self.info_pub = node.create_publisher(CameraInfo, f'{TOPIC}/camera_info', 2)
        from sensor_msgs.msg import PointCloud2
        self.depth_pub = node.create_publisher(PointCloud2, DEPTH_TOPIC, 2)

        fx, fy, cx, cy = intrinsics()
        self.info = CameraInfo(width=WIDTH, height=HEIGHT, distortion_model='plumb_bob')
        self.info.header.frame_id = FRAME
        self.info.d = [0.0] * 5
        self.info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        self.info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        self.info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]

        # The camera's frames, as the driver names them. head_camera_link is the URDF's d435_link (x forward);
        # the optical frame is z forward, x right, y down.
        mount = TransformStamped()
        mount.header.frame_id, mount.child_frame_id = 'd435_link', LINK
        mount.transform.rotation.w = 1.0
        optical = TransformStamped()
        optical.header.frame_id, optical.child_frame_id = LINK, FRAME
        optical.transform.rotation.x, optical.transform.rotation.y = -0.5, 0.5
        optical.transform.rotation.z, optical.transform.rotation.w = -0.5, 0.5
        # The sim's depth view starts where the color one does; on the robot the driver publishes the real offset.
        depth_optical = TransformStamped()
        depth_optical.header.frame_id, depth_optical.child_frame_id = LINK, DEPTH_FRAME
        depth_optical.transform.rotation = optical.transform.rotation
        self.static_tf = StaticTransformBroadcaster(node)
        self.static_tf.sendTransform([mount, optical, depth_optical])

    def start(self):
        try:
            self.renderer = mujoco.Renderer(self.model, HEIGHT, WIDTH)
            self.depth_renderer = mujoco.Renderer(self.model, DEPTH_HEIGHT, DEPTH_WIDTH)
            self.depth_renderer.enable_depth_rendering()
        except Exception as error:   # no display or GPU: carry on without the camera
            self.node.get_logger().warn(f'No head camera: rendering failed to start ({error}).')
            self.renderer = self.depth_renderer = None

    def watched(self):
        """Whether anyone looks at the color image. g1.launch.py's republish always subscribes to the raw one, so
        it counts only past that one, or through its compressed stream."""
        return (self.node.count_subscribers(f'{TOPIC}/image_raw') > 1
                or self.node.count_subscribers(f'{TOPIC}/image_raw/compressed') > 0)

    def render(self, data, stamp):
        # Color is for the operator, and at 10 ms a frame it's most of the sim's rendering: skip it unwatched.
        if self.renderer is None or not self.watched():
            return
        self.renderer.update_scene(data, camera=NAME)
        pixels = self.renderer.render()
        msg = self.Image(height=HEIGHT, width=WIDTH, encoding='rgb8', is_bigendian=0, step=WIDTH * 3)
        msg.header.stamp, msg.header.frame_id = stamp, FRAME
        msg.data = pixels.tobytes()
        self.info.header.stamp = stamp
        self.image_pub.publish(msg)
        self.info_pub.publish(self.info)

    def render_depth(self, data, stamp):
        if self.depth_renderer is None:
            return
        from std_msgs.msg import Header
        self.depth_renderer.update_scene(data, camera=DEPTH_NAME)
        points = depth_points(self.depth_renderer.render(), self.rng)
        self.depth_pub.publish(xyz_cloud(points, Header(stamp=stamp, frame_id=DEPTH_FRAME)))

    def close(self):
        for renderer in (self.renderer, self.depth_renderer):
            if renderer is not None:
                renderer.close()
