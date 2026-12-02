# G1 runbook: laptop to Unitree G1 control

The commands to run the real G1 from an Ubuntu laptop on its Ethernet cable, then everything needed to check,
debug and understand it. Tested on 2026-12-01 ([test_day_2026-12-01.md](test_day_2026-12-01.md)). Background:
[g1_bringup.md](g1_bringup.md).

**Where each command runs.** Every command block is labelled:

| Label | Where | How you get there |
|---|---|---|
| `[LAPTOP]` | a normal terminal on the laptop | open a terminal |
| `[DOCKER]` | inside our dev container, with the robot's ROS settings loaded | `g1sh` (set up in 0.2), or the three lines in 0.2 |
| `[JETSON]` | on the robot's Jetson, over SSH | `ssh unitree@192.168.123.164` (password `123` or `Unitree0408`) |
| `[JETSON-DOCKER]` | inside our robot container on the Jetson | Section 5.3 |

---

# Section 1: Setup commands to start and control the G1

## 1.0 One-time setup on a new laptop

Skip whatever is already done. On this laptop (turtlebot) all of it is done.

**0.1 Repo, image, robot settings** `[LAPTOP]`
```bash
cd ~ && git clone https://github.com/university-of-toronto-humanoid-robotics/humanoid.git
cd ~/humanoid/docker && docker compose -f compose.linux.yaml build        # 30-60 min
nvidia-smi || sed -i '/^    gpus: all$/d' compose.linux.yaml            # no NVIDIA GPU: remove gpus (local only)
```
Create `~/humanoid/docker/cyclonedds_laptop.xml` (put **the laptop's wired address** in it):
```xml
<?xml version="1.0" encoding="UTF-8"?>
<CycloneDDS xmlns="https://cdds.io/config">
  <Domain Id="any"><General><Interfaces>
    <NetworkInterface address="192.168.123.186"/>
  </Interfaces></General></Domain>
</CycloneDDS>
```
Create `~/humanoid/docker/robot_env.sh`:
```bash
export ROS_DOMAIN_ID=0
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file:///workspaces/humanoid/docker/cyclonedds_laptop.xml
source /opt/ros/jazzy/setup.bash
source /workspaces/humanoid/ros2_ws/install/setup.bash
```
LiDAR: in `~/humanoid/ros2_ws/src/perception/livox_ros_driver2/config/MID360_config.json`, set the four
`*_ip` data addresses (`cmd_data_ip`, `push_msg_ip`, `point_data_ip`, `imu_data_ip`) to the laptop's address and
`"ip"` to the LiDAR's (Section 5.1). These three files are laptop-specific: **don't commit them.**

Power: Settings → Power → automatic suspend **off**; Privacy → Screen lock **off**.

**0.2 The `g1sh` helper**: one word to get a `[DOCKER]` shell. It waits for the container if it isn't up yet. `[LAPTOP]`
```bash
mkdir -p ~/.local/bin && cat > ~/.local/bin/g1sh <<'EOF'
#!/bin/bash
# A shell in the humanoid dev container with the G1's ROS settings (domain 0, CycloneDDS on the wired port).
cd ~/humanoid/docker || exit 1
until docker compose -f compose.linux.yaml ps --status running --services 2>/dev/null | grep -qx dev; do
  echo "waiting for the container (T1: docker compose up)..."; sleep 2
done
exec docker compose -f compose.linux.yaml exec dev bash -c \
  'source /workspaces/humanoid/docker/robot_env.sh && cd /workspaces/humanoid && exec bash'
EOF
chmod +x ~/.local/bin/g1sh
```
Log out and in once, so `~/.local/bin` is on the PATH. Without `g1sh`, a `[DOCKER]` shell is:
```bash
cd ~/humanoid/docker && docker compose -f compose.linux.yaml exec dev bash
source /workspaces/humanoid/docker/robot_env.sh
```

**0.3 The Terminator layout**: six terminals in one window, T2-T6 already inside the container. `[LAPTOP]`

This is a separate config file, so your own Terminator settings stay as they are.
```bash
mkdir -p ~/.config/terminator && cat > ~/.config/terminator/g1_config <<'EOF'
[global_config]
[keybindings]
[profiles]
  [[default]]
    scrollback_lines = 5000
[layouts]
  [[g1]]
    [[[window0]]]
      type = Window
      parent = ""
      size = 1800, 1000
    [[[top_bottom]]]
      type = VPaned
      parent = window0
    [[[top]]]
      type = HPaned
      parent = top_bottom
      order = 0
    [[[top_right]]]
      type = HPaned
      parent = top
      order = 1
    [[[bottom]]]
      type = HPaned
      parent = top_bottom
      order = 1
    [[[bottom_right]]]
      type = HPaned
      parent = bottom
      order = 1
    [[[t1]]]
      type = Terminal
      parent = top
      order = 0
      title = T1 LAPTOP
    [[[t2]]]
      type = Terminal
      parent = top_right
      order = 0
      title = T2 DOCKER stack
      command = bash -lc 'g1sh; exec bash'
    [[[t3]]]
      type = Terminal
      parent = top_right
      order = 1
      title = T3 DOCKER e-stop
      command = bash -lc 'g1sh; exec bash'
    [[[t4]]]
      type = Terminal
      parent = bottom
      order = 0
      title = T4 DOCKER bag
      command = bash -lc 'g1sh; exec bash'
    [[[t5]]]
      type = Terminal
      parent = bottom_right
      order = 0
      title = T5 DOCKER drive
      command = bash -lc 'g1sh; exec bash'
    [[[t6]]]
      type = Terminal
      parent = bottom_right
      order = 1
      title = T6 DOCKER checks
      command = bash -lc 'g1sh; exec bash'
[plugins]
EOF
```
Open it with: `terminator -u -g ~/.config/terminator/g1_config -l g1`. T2-T6 show "waiting for the container"
until step 3 below, then turn into `root@...` container shells by themselves. Tested 2026-12-01 without the robot.
- **`-u` is needed** if a Terminator window is already open. Without it, the command hands the request to the open
  Terminator, which doesn't know this layout, and nothing appears.
- Starting it from **VS Code's terminal** (VS Code installed as a snap) can fail with `symbol lookup error ...
  libpthread`. Start it from a normal terminal or the app launcher instead.
- To split by hand instead: **Ctrl+Shift+O** (above/below), **Ctrl+Shift+E** (side by side), and type `g1sh` in
  each new terminal.

## 1.1 The terminals

```
┌───────────────────────────┬───────────────────────────┬───────────────────────────┐
│ T1  LAPTOP                │ T2  DOCKER  stack         │ T3  DOCKER  E-STOP        │
│ network, container, ssh   │ g1.launch.py (+ RViz)     │ stop command, typed ready │
├───────────────────────────┼───────────────────────────┼───────────────────────────┤
│ T4  DOCKER  bag           │ T5  DOCKER  drive         │ T6  DOCKER  checks / nav  │
│ ros2 bag record           │ start, keyboard / console │ hz, echo, navigator       │
└───────────────────────────┴───────────────────────────┴───────────────────────────┘
```

## 1.2 Start: every session, in this order

Robot **hanging in the gantry**, powered on, Unitree's normal state. Safety holds the Unitree remote.

**1. Network** `[LAPTOP]` T1. Wi-Fi off, Ethernet into the robot, wired IPv4 set to Manual: `192.168.123.186`,
mask `255.255.255.0`, no gateway.
```bash
nmcli radio wifi off
ip -br addr                                   # the wired card shows 192.168.123.186
ping -c 2 192.168.123.161                     # Unitree motor computer: must answer
ping -c 2 192.168.123.120                     # LiDAR: must answer
```

**2. Open the terminals** `[LAPTOP]` T1 (skip if Terminator is already open with the layout):
```bash
terminator -u -g ~/.config/terminator/g1_config -l g1 &
```

**3. Start the container on the robot's network** `[LAPTOP]` T1:
```bash
xhost +local:root
cd ~/humanoid/docker
ROS_DOMAIN_ID_HUMANOID=0 ROS_DISCOVERY_RANGE=SUBNET docker compose -f compose.linux.yaml up -d
```
T2-T6 become container shells.

**4. Is the robot heard?** `[DOCKER]` T6:
```bash
ros2 topic hz /lowstate                       # ~1000 Hz. Ctrl+C. Nothing: Section 3
```
First time, or after a `git pull`: `cd /workspaces/humanoid/ros2_ws && colcon build --symlink-install` (T6).

**5. Launch the stack.** Robot **still for 5 s**. `[DOCKER]` T2:
```bash
ros2 launch bringup g1.launch.py sim:=false policy_type:=rsl_rl_g1_flat \
  checkpoint:=/workspaces/humanoid/training/models/g1_walk/model_12400.pt
```
RViz opens. Expected and harmless: `No RealSense devices were found!`; without a GPU, `elevation_mapping_node ...
process has died`. Then `[DOCKER]` T6:
```bash
ros2 topic echo --once /walk_controller/state     # data: wait
```

**6. Hand the motors to us: debug mode.** Safety: robot in damping, then **L2 + R2** on the Unitree remote.
`[DOCKER]` T6:
```bash
ros2 topic hz /lowcmd                         # must print NOTHING. ~1 kHz = Unitree still in control: L2 + R2 again
```
**Never start with `/lowcmd` already active.** Lower the robot until the feet just touch, rope slack but attached.

**7. Record** `[DOCKER]` T4:
```bash
mkdir -p /workspaces/humanoid/bags && cd /workspaces/humanoid/bags
ros2 bag record -o $(date +%H%M)_run /lowstate /lowcmd /joint_states /tf /tf_static /livox/lidar /livox/imu \
  /Odometry /path /cmd_vel /cmd_vel/teleop /cmd_vel/nav /walk_controller/state /navigator/state /g1/tilt /g1/velocity
```

**8. The e-stop, typed and NOT sent** `[DOCKER]` T3:
```bash
ros2 service call /walk_controller/stop std_srvs/srv/Trigger
```
Enter → the motors go soft (`damp`) and the gantry catches the robot. It stays limp until the launch (T2) is restarted.

**9. Take control** `[DOCKER]` T5:
```bash
ros2 service call /walk_controller/start std_srvs/srv/Trigger
```
`wait` → `stand` (2 s ease-in) → `walk`. Check in T6: `ros2 topic echo /g1/tilt` shows under about 2°, and
`ros2 topic hz /lowcmd` shows ~50 Hz. Watch for a calm stand.

## 1.3 Control: keyboard (teleop)

`[DOCKER]` T5:
```bash
ros2 run teleop keyboard_teleop
```
| Key | | Key | |
|---|---|---|---|
| `w` / `s` | forward / back +0.1 m/s per press | `q` / `e` | turn left / right |
| `a` / `d` | step left / right | **`space`** | **stop** |
| Ctrl+C | stop and quit | | |

Releasing a key does **not** stop the robot: only `space` does. First try: `w` once, a few steps, `space`.

**With the operator console window instead** (Section 2.4):
```bash
ros2 launch teleop console.launch.py controller:=false                       # [DOCKER] T6: the window
ros2 run teleop keyboard_teleop --ros-args -p declare_autonomy:=false        # [DOCKER] T5: the keys
```
**With a PS4 controller** (USB into the laptop): `ros2 launch teleop console.launch.py` in T5. OPTIONS unlocks
(sticks let go), sticks drive, CIRCLE stops.

## 1.4 Control: autonomous (walk to a goal)

> ⚠️ **Not yet safe outside the gantry.** The odometry failed its move-and-return check on 2026-12-01
> (34-68 cm off). Robot in the gantry, short goals, `max_speed:=0.3`.

With the robot standing (1.2 step 9), `[DOCKER]` T6:
```bash
ros2 run navigation navigator --ros-args -p map_frame:=odom -p speed_feedback:=false -p max_speed:=0.3
```
Give it a goal, either way:
- **RViz** (T2's window): Fixed Frame `odom` → toolbar **2D Goal Pose** → click 1 m in front of the robot.
- **Command line** `[DOCKER]` T5. `odom` starts at the robot, with x forward and y left at launch time:
  ```bash
  ros2 topic pub --once /goal_pose geometry_msgs/msg/PoseStamped \
    "{header: {frame_id: odom}, pose: {position: {x: 1.0, y: 0.0, z: 0.0}, orientation: {w: 1.0}}}"
  ```
It walks there at ≤ 0.3 m/s and stops (`/navigator/state`: `following` → `arrived`). To stop it:
```bash
ros2 service call /navigator/stop std_srvs/srv/Trigger        # stands still (doesn't go limp)
```
Any non-zero keyboard or PS4 command also takes over and stops the navigator at once.

## 1.5 Shut down

1. `[DOCKER]` T3: Enter on the stop command (robot `damp`). Safety: damping on the remote.
2. Ctrl+C in T4 (bag), T5/T6 (teleop, navigator), then T2 (the launch).
3. `[LAPTOP]` T1:
   ```bash
   cd ~/humanoid/docker && docker compose -f compose.linux.yaml down
   sudo chown -R $USER:$USER ~/humanoid/bags        # bags are written as root
   ```

**Restarting after a stop** (the controller stays limp): Ctrl+C T2, relaunch it (1.2 step 5, robot still),
check `/lowcmd` (step 6), then start (step 9).

---

# Section 2: Feedback: checking what the robot is doing

All `[DOCKER]` (T6) unless marked otherwise.

## 2.1 Health check: rates
```bash
ros2 topic hz /lowstate          # ~1000 Hz   robot state from Unitree
ros2 topic hz /lowcmd            # 0 before start (else Unitree is in control); ~50 Hz after start (ours)
ros2 topic hz /joint_states      # ~50 Hz
ros2 topic hz /livox/lidar       # ~10 Hz
ros2 topic hz /livox/imu         # ~200 Hz
ros2 topic hz /Odometry          # ~10 Hz     FAST-LIO
ros2 topic hz /height_scan       # ~50 Hz     only with a GPU (elevation map)
ros2 topic hz /cmd_vel           # ~20 Hz while teleop or the navigator runs
```

## 2.2 State and values
```bash
ros2 topic echo /walk_controller/state            # wait | stand | walk | damp
ros2 topic echo /g1/tilt                          # degrees from upright
ros2 topic echo /g1/velocity                      # measured walking speed
ros2 topic echo /cmd_vel                          # the speed command the controller gets
ros2 topic echo /navigator/state                  # idle | following | arrived | stopped | lost
ros2 topic echo /lowstate --field tick            # counts up by 1 per message: no duplicates
ros2 topic echo /lowstate --field imu_state.rpy   # IMU roll, pitch, yaw (rad)
ros2 topic echo --once /joint_states              # all 29 joint angles (rad)
ros2 run tf2_ros tf2_echo odom pelvis             # the robot's pose from the odometry
ros2 topic echo --once /height_scan/observed_share   # > 0.5: the map has seen most of the scan (GPU only)
```

## 2.3 Who is talking
```bash
ros2 node list                                    # our nodes
ros2 topic list                                   # all topics, Unitree's included
ros2 topic info -v /lowcmd                        # who publishes motor commands (must be only us after start)
ros2 service list | grep -E "walk_controller|navigator"
ros2 param get /walk_controller policy_type
```

## 2.4 Operator console (GUI)
The operator's window: camera, status lights, banners (ROBOT LINK LOST, FALLEN, MOTORS LIMP...), speed vs command,
tilt, policy and navigator buttons, event log.
```bash
ros2 launch teleop console.launch.py controller:=false     # + keyboard_teleop -p declare_autonomy:=false (1.3)
ros2 launch teleop console.launch.py                       # with a PS4 controller plugged in
ros2 launch teleop console.launch.py competition:=true     # trial mode: sim-only controls hidden
```
In the laptop-only setup the camera panel stays empty (the RealSense is on the Jetson: Section 5.2). The log is in
`ros2_ws/log/operator/console_<date>.log`.

## 2.5 RViz
`g1.launch.py` opens it (`rviz:=false` to skip). On its own:
```bash
rviz2 -d /workspaces/humanoid/ros2_ws/src/bringup/rviz/perception.rviz
```
**Fixed Frame `odom`.** Useful displays (Add → By topic): `/robot_description` (RobotModel), `/cloud_registered`,
`/Laser_map`, `/cloud_self_filtered`, `/path`, `/Odometry`, `/height_scan/points`, `/navigator/path`. If RViz
doesn't open: `[LAPTOP] xhost +local:root`, then relaunch.

## 2.6 Foxglove (any laptop, even without ROS)
Add `foxglove:=true` to the launch (T2):
```bash
ros2 launch bringup g1.launch.py sim:=false foxglove:=true policy_type:=rsl_rl_g1_flat \
  checkpoint:=/workspaces/humanoid/training/models/g1_walk/model_12400.pt
```
Foxglove app → Open connection → Foxglove WebSocket → `ws://localhost:8765` (on this laptop), or
`ws://192.168.123.186:8765` from another laptop on the robot's cable. In Setup 2: `ws://192.168.123.164:8765`.
Panels: **3D** (display frame `odom`; `/robot_description`, `/cloud_self_filtered`, `/cloud_registered`, `/path`,
`/height_scan/points`), **Plot** (`/g1/tilt.data`), **Raw Messages** (`/walk_controller/state`), **Image**
(`/g1/head_camera/color/image_raw/compressed`, Setup 2). Foxglove can't draw `/livox/lidar` (Livox's own format):
use `/cloud_self_filtered`.

## 2.7 Camera only, and the ROS graph
```bash
ros2 launch teleop operator.launch.py      # the head camera in a window (decompressed on the laptop)
rqt_graph                                  # who publishes / subscribes to what
```

## 2.8 Recordings
```bash
ros2 bag info /workspaces/humanoid/bags/<bag>                 # topics, counts, duration
ros2 bag play /workspaces/humanoid/bags/<bag> --clock         # replay (with nothing else running), watch in RViz
df -h /                                                       # [LAPTOP] free disk: ~0.5 GB per recorded minute
```

---

# Section 3: Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ping .161` fails | cable, laptop address | `[LAPTOP] ip -br addr`; another port on the robot |
| `/lowstate` silent | Wi-Fi on; laptop not `.186`; `cyclonedds_laptop.xml` has another address; shell without `robot_env.sh`; container started without `ROS_DOMAIN_ID_HUMANOID=0 ROS_DISCOVERY_RANGE=SUBNET` | fix it, then `docker compose ... down` and `up -d` again with the two settings |
| `/livox/lidar` silent | LiDAR sends to another machine; wrong LiDAR address; another program holds it | `MID360_config.json` (Section 5.1); `colcon build --packages-select livox_ros_driver2`; on the Jetson: `sudo ss -ulnp \| grep 56` |
| No `/Odometry` | no LiDAR; FAST-LIO crashed | its lines in T2 |
| Odometry drifts or ends far from start | people or the gantry moving near the LiDAR | keep people behind the robot; record a bag and replay |
| Elevation map `process has died` | no NVIDIA GPU / CuPy | expected on this laptop. Flat policy, or Setup 2 (Jetson) |
| `/lowcmd` ~1 kHz before our start | Unitree's controller still active | L2 + R2 again; check 0 Hz. **Don't start** |
| `start` says `no /lowstate yet` | robot not heard | `/lowstate` first |
| Robot goes limp by itself | `/lowstate` gap > 0.1 s (cable, laptop stalled), or it tipped over | T2's log line says which; secure the cable, close other programs |
| Robot shakes or kicks | gains, joint order, IMU | **e-stop**; redo the joint check ([robot_test_day_laptop.md](robot_test_day_laptop.md) D-5); keep the bag |
| `Package 'teleop' not found` | not inside the container, or `robot_env.sh` not sourced | `g1sh` |
| Keys do nothing | typed at the shell prompt, not in `keyboard_teleop` | run `ros2 run teleop keyboard_teleop` first, click into that terminal |
| `colcon build`: CMakeCache "different directory" | `build/` made outside the container | `rm -rf build install log` in `ros2_ws`, build again |
| Container won't start: "could not select device driver" | `gpus: all` without an NVIDIA GPU | remove it from `compose.linux.yaml` |
| RViz: "could not connect to display" | windows not allowed | `[LAPTOP] xhost +local:root` |
| RViz: "message too old" / extrapolation | laptop clock differs from the robot's | compare `date` with `[JETSON] date`; set the laptop's |
| Bags/files have a lock icon | written by root in the container | `[LAPTOP] sudo chown -R $USER:$USER ~/humanoid/bags` |
| `ros2 bag record` errors about `/lf/...` | Unitree topics with two types | harmless if you didn't ask for them |
| Livox driver `exit code -11` on Ctrl+C | the driver crashes on shutdown | harmless |
| Navigator `lost` | no odometry (FAST-LIO stopped) for 0.5 s | check `/Odometry` |

---

# Section 4: Robot and communication reference

## 4.1 Addresses (Unitree factory defaults: confirm on each robot)
| Device | Address | Notes |
|---|---|---|
| Unitree motor computer | `192.168.123.161` | publishes `/lowstate`, obeys `/lowcmd` |
| Mid-360 LiDAR | `192.168.123.120` | some units `.20`. Discovery broadcast on UDP 56000 |
| Jetson (Orin, onboard) | `192.168.123.164` | `ssh unitree@...`, password `123` or `Unitree0408`. RealSense on its USB |
| This laptop | `192.168.123.186` | any free `.x`; must match `cyclonedds_laptop.xml` and `MID360_config.json` |
| Network | `192.168.123.0/24` | no gateway, no internet |

## 4.2 How the pieces talk
- **DDS (ROS 2's network layer).** Unitree's software speaks plain DDS, so `/lowstate` and `/lowcmd` appear as ROS
  topics. Required on our side: `ROS_DOMAIN_ID=0`, `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`, and a CycloneDDS config
  pinned to the wired card (`CYCLONEDDS_URI`). Discovery is multicast on the wired network.
- **The container** uses `network_mode: host`: it is on the laptop's network directly. `ROS_DOMAIN_ID_HUMANOID=0`
  and `ROS_DISCOVERY_RANGE=SUBNET` override its safe defaults (domain 42, localhost only).
- **LiDAR: raw UDP, not ROS.** The Mid-360 pushes to the addresses in `MID360_config.json`. The Livox driver turns
  them into ROS topics. Ports on the receiving computer: point cloud **56301**, IMU **56401**, push messages 56201,
  commands 56101.
- **`/lowcmd` is checked by the robot:** `mode_machine` must equal the robot's (copied from `/lowstate`), and a
  CRC-32 over the message must be right ([lowcmd.py](../ros2_ws/src/policy/policy/lowcmd.py)). Otherwise the robot
  ignores it silently.
- **One `/lowcmd` sender.** Unitree's own controller sends at ~1 kHz in normal mode. Debug mode (L2 + R2) stops it.

## 4.3 Topics
| Topic | Type | Rate | From → to |
|---|---|---|---|
| `/lowstate` | `unitree_hg/LowState` | ~1 kHz | robot → us: 29 joints (q, dq, torque), pelvis IMU, remote (`wireless_remote`), `tick`, `mode_machine` |
| `/lowcmd` | `unitree_hg/LowCmd` | 50 Hz (ours) | us → robot: per motor `mode`, target `q`, `kp`, `kd` + CRC |
| `/joint_states` | `sensor_msgs/JointState` | 50 Hz | `joint_state_bridge` |
| `/livox/lidar` | `livox_ros_driver2/CustomMsg` | 10 Hz | Livox driver |
| `/livox/imu` | `sensor_msgs/Imu` | 200 Hz | Livox driver |
| `/Odometry`, `/path` | `nav_msgs/Odometry`, `Path` | 10 Hz | FAST-LIO |
| `/cloud_registered`, `/Laser_map` | `PointCloud2` | | FAST-LIO |
| `/cloud_self_filtered` | `PointCloud2` | 10 Hz | scan without the robot's body → elevation map |
| `/height_scan` | `Float32MultiArray` (693) | 50 Hz | terrain around the feet → height-map policy |
| `/height_scan/points`, `/observed_share`, `/feet_share` | | | the scan as points; how much is really observed |
| `/cmd_vel/teleop` | `Twist` | 20 Hz | keyboard / gamepad teleop |
| `/cmd_vel/nav` | `Twist` | 20 Hz | navigator |
| `/cmd_vel` | `Twist` | | `cmd_vel_mux` → `walk_controller` (operator wins) |
| `/goal_pose` | `PoseStamped` | | RViz 2D Goal Pose → navigator |
| `/walk_controller/state` | `String`, latched | on change | `wait` / `stand` / `walk` / `damp` |
| `/navigator/state`, `/navigator/path` | `String`, `Path` | | navigator |
| `/g1/tilt`, `/g1/velocity` | `Float32`, `TwistStamped` | | `robot_status` |
| `/g1/head_camera/color/image_raw/compressed` | `CompressedImage` | 15 Hz | RealSense (Jetson) → console |
| `/operator/heartbeat`, `/g1/autonomy_mode` | | 5 Hz, latched | console |

**Services:** `/walk_controller/start`, `/walk_controller/stop`, `/navigator/start`, `/navigator/stop` (all
`std_srvs/srv/Trigger`).

## 4.4 The controller and its safety
```
 wait ──/walk_controller/start──► stand (2 s ease-in) ──► walk (policy; zero command = balance in place)
 any ──stop service / no /lowstate for 0.1 s / tipped over──► damp (soft motors; stays until relaunch)
```
- `wait` sends **nothing** on `/lowcmd`.
- No `/cmd_vel` for 0.5 s: it stands still. Teleop sends zeros when it quits.
- Laptop-only setup: the controller runs on the laptop, so **a pulled cable means `damp` after 0.1 s.** Fine in the
  gantry. For free walking, run the stack on the Jetson (Setup 2, [g1_bringup.md](g1_bringup.md) §4).

## 4.5 Policies
| `policy_type` | Checkpoint | Reads | Needs |
|---|---|---|---|
| `rsl_rl_g1_flat` | `training/models/g1_walk/model_12400.pt` | 98 values from `/lowstate` + command | nothing else. **Flat floor** |
| `rsl_rl_g1_heightmap` | `training/models/g1_open_heightmap/model_10992.pt` | + the 693-point `/height_scan` | elevation map → **CUDA GPU** |

Speed limits (trained range): forward −0.5 to 1.0 m/s, sideways ±0.5 m/s, turning ±0.5 rad/s.

## 4.6 Files that set up communication
| File | Sets |
|---|---|
| `docker/compose.linux.yaml` | the laptop container (host network, GPU) |
| `docker/cyclonedds_laptop.xml` | DDS on the laptop's wired address |
| `docker/robot_env.sh` | domain 0, CycloneDDS, ROS + workspace |
| `docker/compose.robot.yaml`, `docker/cyclonedds_robot.xml` | the same for the Jetson (Setup 2) |
| `ros2_ws/src/perception/livox_ros_driver2/config/MID360_config.json` | LiDAR address and where it sends |
| `ros2_ws/src/perception/fast_lio/config/mid360.yaml` | FAST-LIO (e.g. `blind: 0.5` m ignored around the LiDAR) |
| `ros2_ws/src/bringup/launch/g1.launch.py` | the whole stack, and the RealSense settings |

---

# Section 5: Setting up the sensors

## 5.1 Mid-360 LiDAR (on the head, Ethernet)
**Find its address** `[LAPTOP]`:
```bash
ping -c 2 192.168.123.120 ; ping -c 2 192.168.123.20
sudo tcpdump -i any -n udp port 56000 -c 3          # neither answers: its broadcast shows its address
```
**Point it at the computer that runs the Livox driver.** Edit
`ros2_ws/src/perception/livox_ros_driver2/config/MID360_config.json`:
```json
"host_net_info" : { "cmd_data_ip" : "192.168.123.186", "push_msg_ip": "192.168.123.186",
                    "point_data_ip": "192.168.123.186", "imu_data_ip" : "192.168.123.186", ... },
"lidar_configs" : [ { "ip" : "192.168.123.120", ... } ]
```
Use `.186` for the laptop or `.164` for the Jetson (the repo's default, Setup 2). Then rebuild `[DOCKER]`:
```bash
cd /workspaces/humanoid/ros2_ws && colcon build --packages-select livox_ros_driver2
```
**Test it alone** (with the stack **not** running) `[DOCKER]`:
```bash
ros2 launch livox_ros_driver2 msg_MID360_launch.py            # T2; look for "Init lds lidar success!"
ros2 topic hz /livox/lidar ; ros2 topic hz /livox/imu          # T6: ~10 Hz and ~200 Hz
```
**Good to know:**
- It's mounted **upside down** on the G1. `g1.launch.py` passes `lidar_upside_down:=true` and `gravity_align`
  handles the mount. That's why the robot must be still for the first second after launch.
- FAST-LIO ignores points within **0.5 m** (`blind`). The elevation map also drops points within 0.6 m of the
  LiDAR's vertical axis (`self_filter`), which removes the robot's own body.
- Only one computer can receive it at a time. If the laptop gets nothing, check nothing on the Jetson holds it:
  `[JETSON] sudo ss -ulnp | grep 56`.

## 5.2 RealSense D435i (head camera, USB to the Jetson)

In the laptop-only setup the laptop **can't** use it: the camera is on the Jetson's USB (the driver reports "no
devices"), and the laptop container doesn't pass USB cameras through. To get the camera, run the stack on the
Jetson (5.3). What it's for:
- **color** → the operator console (`/g1/head_camera/color/image_raw/compressed`, 640×360, 15 fps),
- **depth** → RViz (`/g1/head_camera/depth/color/points`). It goes into the elevation map only with
  `depth_in_map:=true`, which was worse in the sim.

**Check the Jetson sees it** `[JETSON]`:
```bash
lsusb | grep -i intel                           # "Intel Corp. RealSense ..." listed
ls /dev/video*                                  # video devices exist
sudo lsof /dev/video* 2>/dev/null               # empty = nothing else (e.g. Unitree's software) is using it
```
**Test it alone** `[JETSON-DOCKER]` (same settings as `g1.launch.py`):
```bash
ros2 launch realsense2_camera rs_launch.py camera_namespace:=g1 camera_name:=head_camera \
  rgb_camera.color_profile:=640x360x15 depth_module.depth_profile:=424x240x15 \
  decimation_filter.enable:=true pointcloud.enable:=true
```
Then `[DOCKER]` on the laptop:
```bash
ros2 topic hz /g1/head_camera/color/image_raw/compressed      # ~15 Hz: the camera reaches the laptop
ros2 launch teleop operator.launch.py                          # see the picture
```
Bandwidth: about 1.7 MB/s compressed. Fine on the cable. On Wi-Fi, lower the resolution or the JPEG quality.

## 5.3 Running the sensors on the Jetson (Setup 2: elevation map + camera + console)

Not yet done on a robot. Full plan, stages and risks: [g1_bringup.md](g1_bringup.md) §4. The commands:

**Survey** `[JETSON]`:
```bash
cat /etc/nv_tegra_release        # R35 = JetPack 5 (CUDA 11), R36 = JetPack 6 (CUDA 12)
df -h /                          # need ~20 GB free
docker info | grep -i runtime    # "nvidia" listed
ping -c 2 github.com             # internet for the build
```
**Install** `[JETSON]`. Use tmux (`tmux new -s g1`, or `tmux attach -t g1` after a disconnect):
```bash
cd ~ && git clone https://github.com/university-of-toronto-humanoid-robotics/humanoid.git
cd ~/humanoid/docker
docker compose -f compose.robot.yaml build                       # JetPack 6
CUPY=cupy-cuda11x docker compose -f compose.robot.yaml build     # JetPack 5 instead
docker compose -f compose.robot.yaml up -d
docker compose -f compose.robot.yaml exec robot bash             # → [JETSON-DOCKER]
```
`[JETSON-DOCKER]`:
```bash
cd /workspaces/humanoid/ros2_ws && colcon build --symlink-install && source install/setup.bash
python3 -c "import cupy; print(cupy.arange(3).sum(), cupy.cuda.runtime.getDeviceProperties(0)['name'])"   # 3 + GPU name
ros2 launch bringup g1.launch.py sim:=false rviz:=false policy_type:=rsl_rl_g1_heightmap \
  checkpoint:=/workspaces/humanoid/training/models/g1_open_heightmap/model_10992.pt
```
`[DOCKER]` on the laptop: **no `g1.launch.py` here.** Just watch and drive:
```bash
ros2 launch teleop console.launch.py controller:=false                    # console with camera
rviz2 -d /workspaces/humanoid/ros2_ws/src/bringup/rviz/perception.rviz    # optional
ros2 run teleop keyboard_teleop --ros-args -p declare_autonomy:=false     # drive
```
Debug mode, the `/lowcmd` 0 Hz check, start and stop are the same as in Section 1. The services work from either
machine.
