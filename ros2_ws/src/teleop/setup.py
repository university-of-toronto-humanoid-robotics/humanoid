from setuptools import setup

package_name = 'teleop'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/operator.launch.py', 'launch/console.launch.py',
                                                 'launch/robot_test.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'keyboard_teleop = teleop.keyboard_teleop:main',
            'gamepad_teleop = teleop.gamepad_teleop:main',
            'robot_status = teleop.robot_status:main',
            'operator_console = teleop.operator_console:main',
        ],
    },
)
