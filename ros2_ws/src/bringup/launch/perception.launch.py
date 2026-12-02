import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration

from launch_ros.actions import Node


def generate_launch_description():
    bringup_dir = get_package_share_directory('bringup')
    fast_lio_dir = get_package_share_directory('fast_lio')
    cupy_dir = get_package_share_directory('elevation_mapping_cupy')

    use_sim_time = LaunchConfiguration('use_sim_time')
    rviz = LaunchConfiguration('rviz')
    lidar_upside_down = LaunchConfiguration('lidar_upside_down')
    depth_in_map = LaunchConfiguration('depth_in_map')

    """
        gravity_align node first aligns odom with gravity by reading the livox accelerometer at startup, then 
        publishes a transform from odom->camera_init to connect the FAST-LIO TF tree (camera_init->body) with
        odom for navigation purposes
        - camera_init is the Mid-360 IMU's pose when FAST-LIO starts, so it inherits the mount orientation
            and any tilt of the torso at that moment. odom is the z-up world frame: gravity_align levels it
            with the accelerometer while the robot stands still at startup, keeping the torso's heading.
        - On the G1, odom's origin is torso_link at startup, using the torso_link -> mid360_imu pose from
            description/g1/g1_29dof_rev_1_0.urdf. odom -> camera_init appears about 1 s after the IMU starts.
        - Also accounts for the IMU->radar offset inside the mid360, which isn't given in the robot urdf, but in mid360.yaml:
            - extrinsic_T [ -0.011, -0.02329, 0.04412 ]: radar relative to IMU.
            - Using SE(3) transform to get precise odom->LiDAR IMU, this works out to be [0.0135, -0.0233, 0.4719]
    """

    # When we use the robot (LiDAR upside down)
    odom_to_camera_init_g1 = Node(
        package='bridge',
        executable='gravity_align',
        parameters=[{'x': 0.0135, 'y': -0.0233, 'z': 0.4719,
                     'roll': 3.141592653589793, 'pitch': 0.05112069379091391, 'yaw': 0.0,
                     'use_sim_time': use_sim_time}],
        condition=IfCondition(lidar_upside_down),
    )
    
    # When we just use the LiDAR (no robot, LiDAR is upright)
    odom_to_camera_init_upright = Node(
        package='bridge',
        executable='gravity_align',
        parameters=[{'use_sim_time': use_sim_time}],
        condition=UnlessCondition(lidar_upside_down),
    )


    # The G1 model. RViz can't resolve the URDF's relative mesh paths, so point them at the installed copy.
    with open(os.path.join(bringup_dir, 'description', 'g1', 'g1_29dof_rev_1_0.urdf')) as urdf:
        robot_description = urdf.read().replace(
            'filename="meshes/', 'filename="package://bringup/description/g1/meshes/')
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{'robot_description': robot_description, 'use_sim_time': use_sim_time}],
        condition=IfCondition(lidar_upside_down),
    )

    # Joins FAST-LIO's tree to the URDF's: odom -> camera_init -> body -> pelvis -> ...
    body_to_pelvis = Node(
        package='bridge',
        executable='body_to_pelvis',
        parameters=[{'use_sim_time': use_sim_time}],
        condition=IfCondition(lidar_upside_down),
    )
    # Upright-LiDAR bags aren't from the G1, so there are no joint states: a stand-in pelvis
    # 0.47 m below the LiDAR, so height_scan still runs on them.
    body_to_pelvis_upright = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        arguments=['--z', '-0.47', '--frame-id', 'body', '--child-frame-id', 'pelvis'],
        parameters=[{'use_sim_time': use_sim_time}],
        condition=UnlessCondition(lidar_upside_down),
    )

    # A Node rather than an include of fast_lio's mapping.launch.py: includes aren't scoped, so its
    # rviz argument would overwrite ours, and its arguments would show up in `ros2 launch -s`.
    fast_lio = Node(
        package='fast_lio',
        executable='fastlio_mapping',
        output='screen',
        parameters=[
            os.path.join(fast_lio_dir, 'config', 'mid360.yaml'),
            # mid360.yaml saves every scan: it keeps them all in memory (about 190 MB a minute) and writes one big
            # .pcd at shutdown. Nothing of ours reads it, and on the Jetson the memory is shared with the GPU.
            # RViz is unaffected: it shows the live topics (/cloud_registered, /Laser_map, /path).
            # dense_publish_en: /cloud_registered (only watched in RViz/Foxglove, nothing of ours reads it) with every
            # scan point (~6,600) instead of the downsampled ~650: a far clearer picture. FAST-LIO's matching is the
            # same either way; it costs ~3 MB/s, only while something subscribes (on Wi-Fi, hide it in Foxglove).
            {'use_sim_time': use_sim_time, 'pcd_save.pcd_save_en': False, 'publish.dense_publish_en': True},
        ],
    )

    # The Mid-360 on the head sees the robot's legs and arms; drop them before elevation mapping, which would add
    # them to the terrain. Upright-LiDAR bags have no robot in them, so there it passes everything through.
    self_filter_g1 = Node(
        package='bridge',
        executable='self_filter',
        parameters=[{'radius': 0.6, 'use_sim_time': use_sim_time}],
        condition=IfCondition(lidar_upside_down),
    )
    self_filter_none = Node(
        package='bridge',
        executable='self_filter',
        parameters=[{'radius': 0.0, 'use_sim_time': use_sim_time}],
        condition=UnlessCondition(lidar_upside_down),
    )

    # The head camera (D435i) looks down at the ground ahead and sees the robot's hands and feet; drop them before
    # elevation mapping. Upright-LiDAR bags have no camera.
    depth_self_filter = Node(
        package='bridge',
        executable='depth_self_filter',
        parameters=[{'use_sim_time': use_sim_time}],
        condition=IfCondition(lidar_upside_down),
    )

    # Elevation mapping node
    # The head camera's cloud goes into the map only with depth_in_map:=true. With it, the walking policy fell far
    # more often in the sim (9 of 10 stairs runs, mostly on flat ground, against 3 of 9 without), most likely from
    # leftovers of the robot's own legs in the cloud; until that is found, the map is the LiDAR's alone. Without it
    # the map listens on an unused topic instead; the camera and depth_self_filter still run, for RViz.
    def elevation_mapping_node(condition, remappings):
        return Node(
            package='elevation_mapping_cupy',
            executable='elevation_mapping_node.py',
            name='elevation_mapping_node',
            output='screen',
            parameters=[
                os.path.join(cupy_dir, 'config', 'core', 'core_param.yaml'),
                os.path.join(bringup_dir, 'config', 'g1_elevation_mapping.yaml'),
                {'use_sim_time': use_sim_time},
            ],
            remappings=remappings,
            condition=condition,
        )

    elevation_mapping_with_depth = elevation_mapping_node(IfCondition(depth_in_map), [])
    elevation_mapping_lidar_only = elevation_mapping_node(
        UnlessCondition(depth_in_map), [('/depth_self_filtered', '/depth_self_filtered/not_mapped')])

    # The elevation map as the height-map policy's 693-point terrain scan, on /height_scan. Needs the pelvis and
    # foot frames above. walk_controller reads it (see g1.launch.py).
    height_scan = Node(
        package='height_scan',
        executable='height_scan_node',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time}],
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', os.path.join(bringup_dir, 'rviz', 'perception.rviz')],
        parameters=[{'use_sim_time': use_sim_time}],
        condition=IfCondition(rviz),
    )

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false',
                              description='Use the bag clock (set true when playing a rosbag)'),
        DeclareLaunchArgument('rviz', default_value='true', description='Open RViz'),
        DeclareLaunchArgument('lidar_upside_down', default_value='true',
                              description='true on the G1 (flipped Mid-360); false for upright-LiDAR bags'),
        DeclareLaunchArgument('depth_in_map', default_value='false',
                              description='true: the head camera\'s depth cloud goes into the elevation map too'),
        odom_to_camera_init_g1,
        odom_to_camera_init_upright,
        robot_state_publisher,
        body_to_pelvis,
        body_to_pelvis_upright,
        self_filter_g1,
        self_filter_none,
        depth_self_filter,
        fast_lio,
        elevation_mapping_with_depth,
        elevation_mapping_lidar_only,
        height_scan,
        rviz_node,
    ])
