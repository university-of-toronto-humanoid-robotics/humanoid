"""The operator station in one command: the operator console, the PS4 controller's driver and gamepad_teleop.

  ros2 launch teleop console.launch.py                      # practice (sim controls shown)
  ros2 launch teleop console.launch.py competition:=true    # a trial: sim-only controls hidden
  ros2 launch teleop console.launch.py controller:=false    # no controller (drive with keyboard_teleop in a terminal,
                                                            #   run with --ros-args -p declare_autonomy:=false)

The console owns /g1/autonomy_mode here, so gamepad_teleop doesn't declare it.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration

from launch_ros.actions import Node


def generate_launch_description():
    controller = IfCondition(LaunchConfiguration('controller'))
    return LaunchDescription([
        DeclareLaunchArgument('competition', default_value='false',
                              description='true: hide sim-only controls, as in a trial'),
        DeclareLaunchArgument('controller', default_value='true',
                              description='Start the PS4 controller driver and gamepad_teleop'),
        DeclareLaunchArgument('camera', default_value='/g1/head_camera/color/image_raw/compressed',
                              description='The compressed camera topic to show'),
        Node(package='joy', executable='game_controller_node', condition=controller),
        Node(package='teleop', executable='gamepad_teleop', condition=controller,
             parameters=[{'declare_autonomy': False}]),
        Node(package='teleop', executable='operator_console', output='screen',
             parameters=[{'competition': LaunchConfiguration('competition'),
                          'camera': LaunchConfiguration('camera')}]),
    ])
