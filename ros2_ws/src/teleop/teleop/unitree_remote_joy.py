"""The Unitree remote (the G1's own handheld controller) as a /joy controller, so gamepad_teleop can drive with it.

The G1 forwards the remote's sticks and buttons inside /lowstate (wireless_remote, 40 bytes). This node decodes them
and republishes them as sensor_msgs/Joy in game_controller_node's standard layout, the one gamepad_teleop expects:

  ros2 run teleop unitree_remote_joy
  ros2 run teleop gamepad_teleop

Controls (gamepad_teleop's, on the Unitree remote):
  left stick up / down      forward / back
  left stick left / right   step left / right
  right stick left / right  turn left / right
  START                     unlock driving (with the sticks let go)
  B                         stop and lock

Only publishes while /lowstate arrives, so gamepad_teleop's timeout stops the robot if the robot goes quiet.

The 40 bytes, from unitree_sdk2's xRockerBtnDataStruct: head[2], a 16-bit button field, then the floats
lx, rx, ry, L2, ly (sticks -1..1, right and up positive), then 16 unused bytes.
"""

import struct

LAYOUT = struct.Struct('<2xH5f16x')
# Bits of the button field (unitree_sdk2's KeySwitchUnion).
BITS = {'R1': 0, 'L1': 1, 'START': 2, 'SELECT': 3, 'R2': 4, 'L2': 5, 'F1': 6, 'F2': 7,
        'A': 8, 'B': 9, 'X': 10, 'Y': 11, 'UP': 12, 'RIGHT': 13, 'DOWN': 14, 'LEFT': 15}
# Which remote button fills each slot of game_controller_node's layout that gamepad_teleop reads
# (1: stop, 6: start). Slot 4 (reset, sim only) is left unpressed.
SLOTS = {1: 'B', 6: 'START'}
N_BUTTONS = 16


def decode(raw):
    """(axes, buttons) in game_controller_node's layout from the 40 wireless_remote bytes. No ROS in here."""
    keys, lx, rx, ry, _l2, ly = LAYOUT.unpack(bytes(raw))
    # ROS joysticks: left and up positive. The remote: right and up positive.
    axes = [-lx, ly, -rx, ry]   # 0: left stick sideways, 1: left stick forward, 2: right stick turn, 3: right stick y
    buttons = [0] * N_BUTTONS
    for slot, name in SLOTS.items():
        buttons[slot] = (keys >> BITS[name]) & 1
    return axes, buttons


def pressed(raw):
    """The names of the remote buttons held down, for checking the mapping."""
    keys = LAYOUT.unpack(bytes(raw))[0]
    return [name for name, bit in BITS.items() if keys >> bit & 1]


def main():
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Joy
    from unitree_hg.msg import LowState

    rclpy.init()
    node = rclpy.create_node('unitree_remote_joy')
    rate = node.declare_parameter('rate', 50.0).value   # /lowstate is ~1 kHz; /joy doesn't need that
    pub = node.create_publisher(Joy, '/joy', 10)
    last = {'t': None}

    def on_lowstate(msg):
        now = node.get_clock().now()
        if last['t'] is not None and (now - last['t']).nanoseconds < 1e9 / rate:
            return
        last['t'] = now
        axes, buttons = decode(msg.wireless_remote)
        joy = Joy()
        joy.header.stamp = now.to_msg()
        joy.axes, joy.buttons = [float(a) for a in axes], buttons
        pub.publish(joy)

    node.create_subscription(LowState, '/lowstate', on_lowstate, qos_profile_sensor_data)
    node.get_logger().info('Unitree remote -> /joy. Run gamepad_teleop: START unlocks, B stops.')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
