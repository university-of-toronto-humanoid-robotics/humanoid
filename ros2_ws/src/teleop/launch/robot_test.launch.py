"""[NEW] First tests on the real G1 from a laptop on the ethernet cable: only what walking needs, nothing that has to
run on the robot's own computer (the LiDAR, the head camera and perception stay off).

  ros2 launch teleop robot_test.launch.py                  # blind walking policy, console and PS4 controller
  ros2 launch teleop robot_test.launch.py console:=false   # no console (run it in another terminal or not at all)

Starts walk_controller (in wait: nothing moves until ~/start), robot_status (tilt for the console), cmd_vel_mux
(/cmd_vel/teleop -> /cmd_vel) and, by default, console.launch.py. Then, with the robot hanging from the gantry:

  ros2 service call /walk_controller/start std_srvs/srv/Trigger   # stand, then walk
  ros2 service call /walk_controller/stop std_srvs/srv/Trigger    # go limp

The full stack with perception is bringup g1.launch.py sim:=false, once the LiDAR and camera run on the robot.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

REPO = os.environ.get('HUMANOID_REPO', '/workspaces/humanoid')   # where the repo is mounted in the container


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('policy_type', default_value='rsl_rl_g1_flat',
                              description='rsl_rl_g1_flat (blind) for the first tests'),
        DeclareLaunchArgument('checkpoint', default_value=f'{REPO}/training/models/g1_walk/model_12400.pt',
                              description='The rsl_rl .pt checkpoint'),
        DeclareLaunchArgument('console', default_value='true', description='Also start the operator console'),
        Node(package='policy', executable='walk_controller', output='screen',
             parameters=[{'policy_type': LaunchConfiguration('policy_type'),
                          'checkpoint': LaunchConfiguration('checkpoint')}]),
        Node(package='teleop', executable='robot_status'),
        Node(package='navigation', executable='cmd_vel_mux'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory('teleop'), 'launch', 'console.launch.py')),
            condition=IfCondition(LaunchConfiguration('console'))),
    ])
