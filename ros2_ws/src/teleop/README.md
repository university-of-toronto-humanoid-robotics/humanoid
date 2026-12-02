# teleop

The operator station: drive the G1 from a keyboard or a PS4 controller, seeing only what the robot sees and reports
(the competition's operator may not look at the robot). The same programs drive the sim and the real robot; for the
robot, see [docs/robot.md](../../../docs/robot.md).

```
 OPERATOR                                              ROBOT (bringup g1.launch.py, sim or real)
 keyboard_teleop / gamepad_teleop ── /cmd_vel/teleop (20 Hz) ─▶ cmd_vel_mux → walk_controller → motors
   status line            ◀── /g1/velocity, /g1/tilt ───── robot_status
 operator console / camera ◀── /g1/head_camera/color/image_raw/compressed ── head camera
```

**Safety:** the robot stands still until the first command, and the gamepad starts locked. `walk_controller` stops
the robot 0.5 s after the last command, so a crashed or disconnected operator can't leave it walking; quitting
teleop sends a stop. A non-zero command takes over from the navigator at once and stops it.

## Try it in the sim

Three shells in the dev container (root [README](../../../README.md)), each with `source ros2_ws/install/setup.bash`:
```bash
ros2 launch bringup g1.launch.py scenario:=room_teleop    # 1. the robot: waits for you after standing up
ros2 launch teleop operator.launch.py                     # 2. the camera window
ros2 run teleop keyboard_teleop                           # 3. driving: click into this terminal before pressing keys
```
Scenarios for driving: `room_teleop` (a room with boxes and steps), `course_teleop` (the course's start area),
`course_teleop_heightmap` (the course's ramps, terrain-aware policy). In these a fall doesn't end the run: `r` /
SHARE stands the robot up where it fell (sim only). The sim runs at about 0.3-0.4× real time.

## Keyboard (`keyboard_teleop`)

| Key | Does |
|---|---|
| `w` / `s` | forward / back, +0.1 m/s per press (−0.5 to 1.0) |
| `a` / `d` | left / right, +0.1 m/s per press (±0.5) |
| `q` / `e` | turn left / right, +0.1 rad/s per press (±0.5) |
| `space` | **stop** (letting go of a key does not stop) |
| `r` | stop, and stand a fallen robot up (sim only) |
| `Ctrl+C` | stop and quit |

Its status line shows the command next to what the robot does:
`MODE TELEOP | cmd x +0.4 ... | actual x +0.37 ... | tilt 0.8 deg`, plus `FALLEN` (tilt over 45°),
`ROBOT LINK LOST` (nothing from the robot for 1 s) and a warning if another program also sends commands.

## PS4 controller (`gamepad_teleop`)

```bash
ros2 run joy game_controller_node     # reads the controller
ros2 run teleop gamepad_teleop        # drives (its own terminal)
```
Laid out like Unitree's remote. Starts **locked**; OPTIONS unlocks only with both sticks let go.

| Control | Does |
|---|---|
| left stick | walk: forward/back up to 1.0/0.5 m/s, sideways up to 0.5 m/s |
| right stick left/right | turn, up to 0.5 rad/s |
| OPTIONS | unlock |
| CIRCLE | stop and lock (also stops the navigator) |
| SHARE | stop, lock, stand a fallen robot up (sim only) |

Letting go of the sticks stops the robot; no controller message for 0.5 s stops and locks it. An Xbox controller
works too (Menu, B, View). Linux: plug it in (USB or Bluetooth); the dev container sees it.

**Windows (WSL), USB only:** in PowerShell as Administrator with [usbipd-win](https://github.com/dorssel/usbipd-win):
`usbipd list`, `usbipd bind --busid <BUSID>` (once), `usbipd attach --wsl --busid <BUSID>` (after every replug).
In WSL: `sudo modprobe usbhid joydev evdev`. Then run the driver in its own container next to the dev container:
```bash
docker run -d --rm --name joy --network humanoid_default --device /dev/input/js0 --device /dev/input/event0 \
  humanoid-dev bash -c 'source /opt/ros/jazzy/setup.bash && ros2 run joy game_controller_node'
```

**The Unitree remote** (untested): `ros2 run teleop unitree_remote_joy` turns the remote's sticks (from `/lowstate`)
into the same input, for `gamepad_teleop` (START unlocks, B stops).

## Operator console

One full-screen window with everything the operator may know during a trial:
```bash
ros2 launch teleop console.launch.py                      # practice, with the PS4 controller
ros2 launch teleop console.launch.py competition:=true    # a trial: sim-only controls hidden
ros2 launch teleop console.launch.py controller:=false    # no controller: drive with keyboard_teleop
                                                          #   (run it with --ros-args -p declare_autonomy:=false)
```
- **Top:** the declared autonomy level (which the rules ask for), the trial timer, lights for the robot link,
  camera, controller, localizer, navigator and walking.
- **Centre:** the camera with its age; banners for ROBOT LINK LOST, FALLEN, MOTORS LIMP, CAMERA STALE (image older
  than 0.5 s), NAVIGATOR LOST.
- **Right:** robot state and policy, the navigator's Start route / Stop, the event log (also in
  `ros2_ws/log/operator/console_<date>.log`).
- Driving stays in `gamepad_teleop`, so it never depends on the window having focus.

Design: [docs/decisions/operator-station.md](../../../docs/decisions/operator-station.md).

## Topics and files

| Topic | From |
|---|---|
| `/cmd_vel/teleop` (`Twist`, 20 Hz) | keyboard / gamepad teleop |
| `/g1/autonomy_mode` (`String`, latched) | teleop, or the console when it runs |
| `/g1/velocity` (`TwistStamped`), `/g1/tilt` (`Float32`) | `robot_status`: measured speed (FAST-LIO) and tilt (IMU) |
| `/g1/head_camera/color/image_raw/compressed` | the head camera (sim or RealSense) |
| `/operator/heartbeat` | the console, 5 Hz |

`teleop/`: `keyboard_teleop.py`, `gamepad_teleop.py`, `robot_status.py`, `operator_console.py` + `console_state.py`,
`unitree_remote_joy.py`. `launch/`: `console.launch.py`, `operator.launch.py`. Tests: `python3 -m pytest test`.
