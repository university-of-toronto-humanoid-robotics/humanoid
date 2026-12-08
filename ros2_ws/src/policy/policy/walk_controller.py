"""Walks the G1 under a trained policy. The same node drives the real robot and the sim.

In:  /lowstate     the robot's joints and pelvis IMU (unitree_hg/LowState)
     /height_scan  the terrain scan, for policies that read the terrain (see the height_scan package)
     /cmd_vel      where to walk: forward and sideways speed (m/s) and turn rate (rad/s), in the robot's frame
Out: /lowcmd       a position target and gains for each motor, 50 times a second (unitree_hg/LowCmd)
     ~/state       wait, stand, walk or damp, whenever it changes
     ~/policy      the active policy, whenever it changes (latched)

It can hold two policies, loaded at start-up: walk (policy_type, checkpoint), which it always starts on, and,
optionally, stairs (stairs_policy_type, stairs_checkpoint). ~/use_stairs and ~/use_walk switch between them while it
walks, from one 50 Hz step to the next, with no stand in between (walk_policy.handover). A switch is refused in any
other state, and to a policy that reads the terrain while there is no fresh scan. Each policy's command range clips
/cmd_vel while it is active.

It moves through these states:
  wait   sends nothing, so the robot stays as it is: perception needs it still while it starts up. Leaves on a
         call to ~/start.
  stand  eases the joints from where they are to the standing pose over stand_time, then holds them there. These
         gains can't balance the robot, so it must be on the gantry.
  walk   the policy is in charge. Entered from stand by itself; a policy that reads the terrain first waits for
         a scan.
  damp   motors only resist motion, so the robot sinks down. Entered on a fault or a call to ~/stop. It stays here
         until the node is restarted. The faults (see safety.py for how the limits were chosen): /lowstate stopped,
         the pelvis tilted past max_tilt (0.5 rad, 29°; stairs_max_tilt, 0.7 rad = 40°, while on the stairs
         policy, which leans more than that climbing), or a waist or arm joint moved faster than max_upper_speed
         (15 rad/s).

In stand and walk every position target is kept within target_margin (0.5 rad) of its joint's range (safety.py).

Sim testing only: with allow_reset (off by default, and only ever set by bringup for a sim scenario with
on_fall: respawn), ~/reset puts it back in wait from any state, so the sim can stand a fallen robot up again.
"""
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from geometry_msgs.msg import Twist
from std_msgs.msg import Float32MultiArray, String
from std_srvs.srv import Trigger
from unitree_hg.msg import LowCmd, LowState

from policy import g1, lowcmd, safety
from policy.walk_policy import handover, make_policy

N = len(g1.JOINTS)
LOWSTATE_TIMEOUT = 0.1   # s without /lowstate before giving up
COMMAND_TIMEOUT = 0.5    # s without /cmd_vel before standing still
SCAN_TIMEOUT = 1.0       # s without /height_scan before standing still
STAIRS_MIN_SPEED = 0.2   # m/s forward the operator must be asking for to switch to stairs: the least it trained on
DAMP_KD = 3.0            # N m s/rad, the damping Unitree's own controller uses when passive
MOTOR_ON = 1


class WalkController(Node):

    def __init__(self):
        super().__init__('walk_controller')
        kind = self.declare_parameter('policy_type', 'rsl_rl_g1_flat').value
        checkpoint = self.declare_parameter('checkpoint', '').value
        scan_topic = self.declare_parameter('scan_topic', '/height_scan').value
        self.stand_time = self.declare_parameter('stand_time', 2.0).value
        allow_reset = self.declare_parameter('allow_reset', False).value   # sim testing only: see the docstring
        self.max_tilt = self.declare_parameter('max_tilt', safety.MAX_TILT).value
        self.stairs_max_tilt = self.declare_parameter('stairs_max_tilt', safety.STAIRS_MAX_TILT).value
        self.max_upper_speed = self.declare_parameter('max_upper_speed', safety.MAX_UPPER_SPEED).value
        self.target_margin = self.declare_parameter('target_margin', safety.TARGET_MARGIN).value
        stairs_kind = self.declare_parameter('stairs_policy_type', '').value
        stairs_checkpoint = self.declare_parameter('stairs_checkpoint', '').value
        self.started = False

        sources = {'walk': (kind, checkpoint)}
        if stairs_kind or stairs_checkpoint:
            if not (stairs_kind and stairs_checkpoint):
                raise ValueError('Set both stairs_policy_type and stairs_checkpoint, or neither')
            sources['stairs'] = (stairs_kind, stairs_checkpoint)
        self.policies = {name: make_policy(*source) for name, source in sources.items()}
        self.kinds = {name: source[0] for name, source in sources.items()}
        if len({(p.dt, p.GAIT_PERIOD) for p in self.policies.values()}) != 1:
            raise ValueError('The walk and stairs policies must have the same control period and gait cycle')
        self.active, self.policy = 'walk', self.policies['walk']
        reading = [p for p in self.policies.values() if p.needs_scan]
        self.scan_size = reading[0].extra_obs if reading else None
        self.default = g1.default_pose()
        self.kp, self.kd = g1.stiffness(), g1.damping()

        self.state = 'wait'
        self.low = self.low_time = None
        self.scan = self.scan_time = None
        self.command, self.command_time = np.zeros(3), None
        self.stand_from = self.stand_start = None

        # Sensor QoS so it hears the robot whichever way it publishes.
        self.create_subscription(LowState, '/lowstate', self.on_lowstate, qos_profile_sensor_data)
        self.create_subscription(Twist, '/cmd_vel', self.on_command, 10)
        if self.scan_size is not None:
            self.create_subscription(Float32MultiArray, scan_topic, self.on_scan, qos_profile_sensor_data)
        self.cmd_pub = self.create_publisher(LowCmd, '/lowcmd', 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.state_pub = self.create_publisher(String, '~/state', latched)
        self.policy_pub = self.create_publisher(String, '~/policy', latched)
        self.create_service(Trigger, '~/start', self.on_start)
        self.create_service(Trigger, '~/stop', self.on_stop)
        for name in self.policies:
            self.create_service(Trigger, f'~/use_{name}',
                                lambda request, response, name=name: self.on_use(name, response))
        if allow_reset:
            self.create_service(Trigger, '~/reset', self.on_reset)
        self.create_timer(self.policy.dt, self.step)
        self.state_pub.publish(String(data=self.state))
        self.publish_policy()
        for name, (source_kind, source_path) in sources.items():
            self.get_logger().info(f'{name}: {source_kind} from {source_path}')
        self.get_logger().info('Starting on walk. Waiting for a call to ~/start.')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def fresh(self, stamp, timeout):
        return stamp is not None and self.now() - stamp <= timeout

    def on_lowstate(self, msg):
        self.low, self.low_time = msg, self.now()

    def on_scan(self, msg):
        if len(msg.data) != self.scan_size:
            self.get_logger().error(f'The scan has {len(msg.data)} values, not {self.scan_size}: ignored.',
                                    throttle_duration_sec=5.0)
            return
        self.scan, self.scan_time = np.array(msg.data, dtype=float), self.now()

    def on_command(self, msg):
        # Clipped to the active policy's range when it's used, in step(), so a switch applies at once.
        self.command, self.command_time = np.array([msg.linear.x, msg.linear.y, msg.angular.z]), self.now()

    def on_use(self, name, response):
        if name == self.active:
            response.success, response.message = True, f'already on {name}'
        elif self.state != 'walk':
            response.success, response.message = False, f'only while walking (state {self.state})'
        elif self.policies[name].needs_scan and not self.fresh(self.scan_time, SCAN_TIMEOUT):
            response.success, response.message = False, f'{name} reads the terrain and there is no fresh scan'
        elif name == 'stairs' and not (self.fresh(self.command_time, COMMAND_TIMEOUT)
                                       and self.command[0] >= STAIRS_MIN_SPEED):
            response.success = False
            response.message = f'walk forward at {STAIRS_MIN_SPEED} m/s or more first: it barely trained standing still'
        else:
            handover(self.policy, self.policies[name])
            previous, self.active, self.policy = self.active, name, self.policies[name]
            self.publish_policy()
            self.get_logger().info(f'Policy: {previous} -> {name}')
            response.success, response.message = True, f'now on {name}'
        return response

    def publish_policy(self):
        self.policy_pub.publish(String(data=f'{self.active} ({self.kinds[self.active]})'))

    def on_start(self, request, response):
        response.success = self.state == 'wait' and self.low is not None
        if response.success:
            self.started = True
        else:
            response.message = 'no /lowstate yet' if self.state == 'wait' else f'already in state {self.state}'
        return response

    def on_stop(self, request, response):
        self.set_state('damp', 'stop requested')
        response.success = True
        return response

    def on_reset(self, request, response):
        self.started = False
        self.command, self.command_time = np.zeros(3), None
        self.stand_from = self.stand_start = None
        if self.active != 'walk':
            self.active, self.policy = 'walk', self.policies['walk']
            self.publish_policy()
        self.set_state('wait', 'reset requested: sim testing only')
        response.success = True
        return response

    def set_state(self, state, why=''):
        if state == self.state:
            return
        self.state = state
        self.state_pub.publish(String(data=state))
        text = f'State: {state}' + (f' ({why})' if why else '')
        # One call per severity: rclpy refuses to log from the same line at a new severity (after a reset).
        if state == 'damp':
            self.get_logger().error(text)
        else:
            self.get_logger().info(text)

    def step(self):
        if self.low is None or (self.state == 'wait' and not self.started):
            return
        began = time.perf_counter()
        self.control_step()
        took = time.perf_counter() - began
        if took > self.policy.dt:
            self.get_logger().warn(f'A control step took {1e3 * took:.0f} ms ({self.active}), over its '
                                   f'{1e3 * self.policy.dt:.0f} ms', throttle_duration_sec=1.0)

    def control_step(self):
        low = self.low
        joint_pos = np.array([m.q for m in low.motor_state[:N]])
        joint_vel = np.array([m.dq for m in low.motor_state[:N]])
        quat = np.array(low.imu_state.quaternion, dtype=float)
        gyro = np.array(low.imu_state.gyroscope, dtype=float)

        if self.state == 'wait':
            self.stand_from, self.stand_start = joint_pos, self.now()
            self.set_state('stand')
        if self.state != 'damp':
            if not self.fresh(self.low_time, LOWSTATE_TIMEOUT):
                self.set_state('damp', f'no /lowstate for {LOWSTATE_TIMEOUT} s')
            else:
                max_tilt = self.stairs_max_tilt if self.active == 'stairs' else self.max_tilt
                why = safety.fault(quat, joint_vel, max_tilt, self.max_upper_speed)
                if why:
                    self.set_state('damp', why)

        if self.state == 'stand':
            share = min((self.now() - self.stand_start) / max(self.stand_time, 1e-3), 1.0)
            target = self.stand_from + share * (self.default - self.stand_from)
            if share >= 1.0:
                if self.policy.needs_scan and not self.fresh(self.scan_time, SCAN_TIMEOUT):
                    self.get_logger().info('Standing until a terrain scan arrives.', throttle_duration_sec=5.0)
                else:
                    self.policy.reset()
                    self.set_state('walk')
        if self.state == 'walk':
            command = self.command if self.fresh(self.command_time, COMMAND_TIMEOUT) else np.zeros(3)
            command = np.clip(command, *np.array(self.policy.COMMAND_RANGE).T)   # `low` is the robot's state
            if self.policy.needs_scan and not self.fresh(self.scan_time, SCAN_TIMEOUT):
                self.get_logger().warn('The terrain scan stopped: standing still on the last one.',
                                       throttle_duration_sec=2.0)
                command = np.zeros(3)
            target = self.policy(gyro, quat, joint_pos, joint_vel, command, self.scan)

        if self.state != 'damp':
            clipped = safety.clip_targets(target, self.target_margin)
            if not np.array_equal(clipped, target):
                worst = int(np.argmax(np.abs(clipped - target)))
                self.get_logger().warn(f'Clipped {g1.JOINTS[worst]} target {target[worst]:.2f} to '
                                       f'{clipped[worst]:.2f} rad', throttle_duration_sec=1.0)
            target = clipped

        msg = LowCmd()
        msg.mode_pr, msg.mode_machine = low.mode_pr, low.mode_machine   # the robot rejects a mismatch
        for i in range(N):
            motor = msg.motor_cmd[i]
            motor.mode = MOTOR_ON
            if self.state == 'damp':
                motor.kd = DAMP_KD
            else:
                motor.q, motor.kp, motor.kd = float(target[i]), float(self.kp[i]), float(self.kd[i])
        msg.crc = lowcmd.crc(msg)
        self.cmd_pub.publish(msg)


def main():
    rclpy.init()
    node = WalkController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
