# Running our software on the real G1

Everything needed for a session with the real robot: how the pieces fit together, how to set them up, and the
steps for every session, with commands. It assumes you can open a terminal and type commands, and nothing else.
Session logs are in [test_day_2026-12-01.md](test_day_2026-12-01.md).

**How to use it:** read Part 1 once (10 min) so the steps make sense. Pick your setup in Part 2 and do its one-time
preparation in Part 3. On robot days, follow Part 4 from the top.

---

## Part 1. How it works

### The machines

The G1 has a small wired network inside it. Every device on it has a fixed address (Unitree sets these at the
factory; check them on your robot, see Part 3):

```
 G1's internal network, 192.168.123.x  (reach it through the Ethernet port on the robot)
 ├─ Unitree's motor computer  .161   runs the motors; you never log in to it
 ├─ Mid-360 LiDAR             .120   the laser scanner on the head (some robots: .20)
 ├─ Jetson                    .164   a small computer inside the robot; the head camera is plugged into it
 └─ your laptop               any free address, e.g. .186, set by hand
```

### How data moves

There are three separate paths. Each has one setting that decides where its data goes:

| Data | How it travels | Its setting |
|---|---|---|
| **Joints and motors**: `/lowstate` (the robot's joint angles and IMU, 1000 times a second) and `/lowcmd` (motor targets we send) | ROS 2 topics. Under the hood ROS 2 uses "DDS"; Unitree's software uses the same, so the robot's messages simply appear as ROS topics, if you use **domain 0** (a channel number) and **CycloneDDS** (the DDS brand the robot uses) | a CycloneDDS file naming the network card to use: `docker/cyclonedds_*.xml` |
| **LiDAR** | the LiDAR sends raw network packets to **one** address | `ros2_ws/src/perception/livox_ros_driver2/config/MID360_config.json` |
| **Head camera** (RealSense D435i) | USB: only the Jetson, which it's plugged into, can read it | none |

### Our software ("the stack")

One command starts it all: `ros2 launch bringup g1.launch.py sim:=false ...`. It runs inside **Docker**, a
container that carries its own Linux and ROS 2 Jazzy, so the computer's own system doesn't matter.

| Piece | What it does |
|---|---|
| Livox driver | LiDAR packets → `/livox/lidar` (10 Hz), `/livox/imu` (200 Hz) |
| RealSense driver | camera → `/g1/head_camera/...` (only on the Jetson) |
| `joint_state_bridge`, `robot_state_publisher` | `/lowstate` → joint angles → where every body part is (TF) |
| `gravity_align` | levels the map using the first second of the LiDAR's IMU: **keep the robot still for 5 s after launching** |
| FAST-LIO | LiDAR + IMU → where the robot is and how it moved (`/Odometry`) |
| Elevation map + `height_scan` | the ground's height around the feet (`/height_scan`). **Needs an NVIDIA GPU** |
| `walk_controller` | runs the walking policy: reads `/lowstate` (+ `/height_scan`) and the speed command `/cmd_vel`, sends `/lowcmd` 50 times a second |
| `cmd_vel_mux` | lets one driver at a time send `/cmd_vel`: you (keyboard / PS4) or the navigator. You always win |
| `robot_status` | `/g1/tilt` (degrees from upright) and `/g1/velocity` |

**The policies** (the trained neural networks that move the legs):
- **Flat** (`rsl_rl_g1_flat`, `training/models/g1_walk/model_12400.pt`): uses only the robot's own joints and IMU.
  Flat floor only, works without a GPU.
- **Height-map** (`rsl_rl_g1_heightmap`, `training/models/g1_open_heightmap/model_10992.pt`): also uses
  `/height_scan`, for stairs and ramps. Needs the elevation map, so a GPU.

### The controller's states

```
 wait ──start──► stand (eases into the standing pose over 2 s) ──► walk (the policy is in charge)
   any state ──stop / no /lowstate for 0.1 s / tilt past 29° / waist or arm joint over 15 rad/s──► damp
                                                       (motors soft; stays soft until relaunched)
```
In `stand` and `walk` it also keeps every joint target within 0.5 rad of that joint's range. The limits are the
parameters `max_tilt`, `max_upper_speed` and `target_margin` (`policy/safety.py` says how they were chosen).
In `wait` our controller sends **nothing** to the motors, so everything before "start" is safe. In `walk`, a zero
speed command means "balance in place"; with no command for 0.5 s it does the same.

### Unitree's own controller

The robot comes with Unitree's controller running and commanding the motors. It must be **switched off** (Unitree's
"debug mode") before ours starts, or both send motor commands. Always confirm `/lowcmd` is silent before starting.

---

## Part 2. Choose your setup

The stack runs on **exactly one** computer. Pick which:

| | **A. Stack on the Jetson** (the target) | **B. Stack on a laptop** |
|---|---|---|
| Height-map policy and elevation map | ✅ (the Jetson's GPU) | only if the laptop has an NVIDIA GPU |
| Head camera | ✅ | ❌ (it's on the Jetson's USB) |
| If the laptop's cable comes out | the robot keeps going; you lose your view | the robot goes limp after 0.1 s (fine in the gantry) |
| Status | ⏳ not run on a robot yet | ✅ tested 2026-12-01 (flat policy stood 6 min) |

Either way **your laptop** is how you watch and drive. What it can do depends on it:
- **Any laptop** (Mac, Windows, Linux): SSH (to type commands on the Jetson) + **Foxglove** (to watch).
  You drive with the keyboard over SSH.
- **An Ubuntu laptop with our dev container**: also **RViz**, the **operator console** (camera, status lights)
  and a **PS4 controller**.

**Rule:** never run `g1.launch.py` on two computers at once: that's two controllers on the motors.

### The settings that depend on your setup

These three places hold an address. Each must name **the computer running the stack** (in setup B, your laptop's
address; it must match what you set in Part 3):

| File | Setting | Setup A | Setup B |
|---|---|---|---|
| `docker/cyclonedds_robot.xml` (A) / `docker/cyclonedds_laptop.xml` (B) | the network card ROS uses | `192.168.123.164` (already set) | your laptop's address |
| `MID360_config.json`, the four `*_ip` addresses in **both** the `MID360` and `Mid360s` sections | where the LiDAR sends | `192.168.123.164` (already set) | your laptop's address |
| `MID360_config.json`, `"ip"` | the LiDAR's own address | `.120` unless your robot differs | the same |

After editing `MID360_config.json`, rebuild that package (Part 3).
The file has two sections because newer G1s ship the **Mid-360s** (it reports device type 35, the Mid-360 reports 9).
The Livox library only talks to a LiDAR whose model has a section, and it uses only the one that matches.

---

## Part 3. One-time preparation

### 3.1 Every laptop: get on the robot's network

1. Plug a cable into the robot's Ethernet port.
2. Give that wired connection a fixed address: **`192.168.123.186`** (any free one works), mask `255.255.255.0`,
   no gateway.
   - Ubuntu: Settings → Network → Wired → ⚙ → IPv4 → Manual.
   - Mac: System Settings → Network → the Ethernet adapter → Details → TCP/IP → Configure IPv4: Manually.
   - Windows: Settings → Network & Internet → Ethernet → IP assignment: Edit → Manual → IPv4.
3. Turn Wi-Fi off while working on the robot (ROS can pick the wrong network otherwise), and turn off the laptop's
   automatic sleep.
4. Check: `ping 192.168.123.161` (motor computer), `ping 192.168.123.120` (LiDAR; try `.20` too),
   `ping 192.168.123.164` (Jetson). Ctrl+C stops `ping`. Write down any address that differs.

**If the LiDAR answers on neither address:** log in to the Jetson (3.3) and run
`sudo tcpdump -i any -n udp port 56000 -c 3`. The LiDAR announces itself every second; the address shown is its own.

### 3.2 Your laptop's viewer

- **Foxglove** (any laptop): install the app from <https://foxglove.dev/download> and make the free account it asks for.
- **RViz / console / PS4** (Ubuntu): our dev container, as in the main README, then:
  1. No NVIDIA GPU? Delete the line `gpus: all` from `docker/compose.linux.yaml` (locally, don't commit it).
  2. Create `docker/cyclonedds_laptop.xml` with your laptop's wired address:
     ```xml
     <?xml version="1.0" encoding="UTF-8"?>
     <CycloneDDS xmlns="https://cdds.io/config">
       <Domain Id="any"><General><Interfaces>
         <NetworkInterface address="192.168.123.186"/>
       </Interfaces></General></Domain>
     </CycloneDDS>
     ```
  3. Create `docker/robot_env.sh`, which puts a shell on the robot's ROS settings:
     ```bash
     export ROS_DOMAIN_ID=0
     export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
     export CYCLONEDDS_URI=file:///workspaces/humanoid/docker/cyclonedds_laptop.xml
     source /opt/ros/jazzy/setup.bash
     source /workspaces/humanoid/ros2_ws/install/setup.bash
     ```
  4. Build the workspace once inside the container (see "a laptop robot shell" below): `cd /workspaces/humanoid/ros2_ws
     && colcon build --symlink-install`. If it complains about a "different directory", delete `build/ install/ log/`
     in `ros2_ws` (left from a build outside the container) and build again.

**A laptop robot shell** (a terminal inside the container with the robot's settings), used throughout Part 4:
```bash
cd ~/humanoid/docker
ROS_DOMAIN_ID_HUMANOID=0 ROS_DISCOVERY_RANGE=SUBNET docker compose -f compose.linux.yaml up -d   # once per session
docker compose -f compose.linux.yaml exec dev bash          # in every new terminal
source /workspaces/humanoid/docker/robot_env.sh
```
For RViz or the console windows, run `xhost +local:root` on the laptop first (once per login).

### 3.3 Setup A: the Jetson

**Log in** from your laptop (password usually `123`, on some robots `Unitree0408`):
```bash
ssh unitree@192.168.123.164
```
Work inside **tmux** there, so a dropped connection doesn't stop what's running: `tmux new -s g1` to start,
`tmux attach -t g1` after reconnecting, `Ctrl+b` then `c` for a new window, `Ctrl+b` then `n` to switch.

**Survey it** (read-only, 5 min):
```bash
cat /etc/nv_tegra_release        # R35 = JetPack 5 (CUDA 11), R36 = JetPack 6 (CUDA 12)
ip -br addr                      # its wired address: expect 192.168.123.164
df -h ~                          # need ~20 GB free, plus room for recordings (0.5 GB per minute)
docker --version; docker info | grep -i runtime    # Docker installed, and "nvidia" listed
sudo ss -ulnp | grep 56          # anything already receiving the LiDAR? (should be empty)
sudo lsof /dev/video* 2>/dev/null   # anything already using the camera? (should be empty)
```
No Docker or no `nvidia` runtime: setup A isn't possible yet; use setup B.

**Get the code** onto the Jetson, either:
- with internet there: `cd ~ && git clone https://github.com/university-of-toronto-humanoid-robotics/humanoid.git`
- without: download `main` as a ZIP from GitHub on your laptop, then
  `scp humanoid-main.zip unitree@192.168.123.164:~` and on the Jetson `unzip humanoid-main.zip && mv humanoid-main humanoid`.
  (`scp` copies a file over the cable, using the same login as `ssh`.)

**Get the robot image** (our software's container, ARM version), either:
- **load a prebuilt one** (no internet needed, 5 min): copy `humanoid-robot-arm64.tar.gz` to the Jetson with `scp`
  like the ZIP, then `docker load < ~/humanoid-robot-arm64.tar.gz`. The prebuilt one is for **JetPack 5**;
- or **build it** on the Jetson (needs internet, 20-35 min):
  ```bash
  cd ~/humanoid/docker
  CUPY=cupy-cuda11x docker compose -f compose.robot.yaml build    # JetPack 5 (R35)
  docker compose -f compose.robot.yaml build                      # JetPack 6 (R36)
  ```

**Start it and build our workspace** (10 min the first time):
```bash
cd ~/humanoid/docker
docker compose -f compose.robot.yaml up -d
docker compose -f compose.robot.yaml exec robot bash
cd ros2_ws && colcon build --symlink-install && source install/setup.bash
python3 -c "import cupy; print(cupy.arange(3).sum(), cupy.cuda.runtime.getDeviceProperties(0)['name'])"
```
The last line must print `3` and the GPU's name: that's what the elevation map needs. If `colcon build` freezes or
is killed, add `--parallel-workers 2` (out of memory). If the GPU line fails, note the error: you can still run the
flat policy.

**A Jetson robot shell**, used throughout Part 4 (inside the container, ROS settings already loaded):
```bash
ssh unitree@192.168.123.164
cd ~/humanoid/docker && docker compose -f compose.robot.yaml exec robot bash
```

### 3.4 Setup B: the laptop runs the stack

Do 3.2's Ubuntu part, then point the LiDAR at the laptop: in
`ros2_ws/src/perception/livox_ros_driver2/config/MID360_config.json` set the four `*_ip` addresses in both the `MID360` and
`Mid360s` sections to your laptop's address (keep `"ip"` as the LiDAR's), and in a laptop robot shell:
```bash
cd /workspaces/humanoid/ros2_ws && colcon build --packages-select livox_ros_driver2
```
These edits are for your laptop only: don't commit them.

---

## Part 4. Every session

Labels say where each command runs:
- **`[stack]`**: a robot shell on the computer running the stack (setup A: a Jetson robot shell; setup B: a laptop
  robot shell). Open one terminal per job: launch, e-stop, recording, driving, checks.
- **`[laptop]`**: your laptop (a laptop robot shell for ROS commands, or Foxglove).

### People and safety
At least three: **Safety** holds the Unitree remote and knows how to put the robot in damping (motors soft) and
does nothing else; **Gantry** handles the hoist, which holds the robot at all times; **Operator** types. Agree on a
stop word. Film every run and keep a log: time, what you did, what happened, the recording's name.

### 1. Connect
Robot hanging in the gantry, powered on, Unitree's controller in its normal state. Laptop cable in, Wi-Fi off,
pings from 3.1 answer. Setup A: log in to the Jetson.

### 2. Is the robot heard?
```bash
ros2 topic hz /lowstate        # [stack]  ~1000 Hz. Ctrl+C to stop. Nothing: see Part 6
```

### 3. Launch the stack, robot still for 5 s
```bash
# [stack], its own terminal. Setup A: add rviz:=false. Add foxglove:=true to watch with Foxglove.
ros2 launch bringup g1.launch.py sim:=false policy_type:=rsl_rl_g1_flat \
  checkpoint:=/workspaces/humanoid/training/models/g1_walk/model_12400.pt
```
Harmless messages: setup B prints `No RealSense devices were found!`, and without a GPU
`elevation_mapping_node ... process has died`. Then `ros2 topic echo --once /walk_controller/state` shows `wait`.

### 4. Watch it `[laptop]`
- **Foxglove**: Open connection → Foxglove WebSocket → `ws://192.168.123.164:8765` (setup A) or
  `ws://localhost:8765` (setup B, on that laptop). The panels are ready-made: once per laptop, Layouts (top left) →
  Import from file → `tools/foxglove/g1_layout.json`; Foxglove keeps it after that. It has a **3D** view following the
  robot (model, `/cloud_registered` coloured by height, `/height_scan/points`, FAST-LIO's `/path`, the navigator's
  path; `/cloud_self_filtered` is there but off), **Raw Messages** of `/walk_controller/state`, a **Plot** of
  `/g1/tilt` and the head camera (setup A). On Wi-Fi, untick `/cloud_registered` if it lags.
  (`/livox/lidar` is in Livox's own format, which Foxglove can't draw.)
- **RViz** (Ubuntu): setup B opens it with the launch; otherwise `rviz2 -d /workspaces/humanoid/ros2_ws/src/bringup/rviz/perception.rviz`.
  Fixed frame `odom`.
- **Operator console** (Ubuntu): `ros2 launch teleop console.launch.py controller:=false` (or without
  `controller:=false` with a PS4 controller plugged into the laptop).

### 5. Check everything before any motor moves
Rates `[stack]` (each `Ctrl+C` after a few seconds):
```bash
ros2 topic hz /livox/lidar      # ~10 Hz
ros2 topic hz /livox/imu        # ~200 Hz
ros2 topic hz /Odometry         # ~10 Hz
ros2 topic hz /joint_states     # ~50 Hz
ros2 topic hz /height_scan      # ~50 Hz (GPU only)
```
Then, with the robot in **damping** (Safety), by hand:
- **Joints**: move one joint at a time (a knee, an arm forward, the waist, an ankle; hips too). The robot model in
  RViz/Foxglove must move the **same joint the same way**. A wrong joint or direction: stop the session there.
- **Tilt**: tip the robot forward a little: `/g1/tilt` rises and the model tips forward.
- **Height map** (GPU only): on flat floor, `/height_scan/points` is a flat sheet at the floor; a box in front shows up.
- **Odometry**: move the robot a metre and back: `/path` follows the motion. (Don't judge it against a tape mark: on
  2026-12-01 the robot ended 16 cm from its mark, and a direct check of the scans showed FAST-LIO was right to
  within ~1 cm. The person put it back 16 cm off.)

### 6. Hand the motors to us
Safety: robot in damping, then **L2 + R2** on the Unitree remote (debug mode). Then `[stack]`:
```bash
ros2 topic hz /lowcmd           # must print NOTHING
```
About 1000 Hz means Unitree's controller is still on: **L2 + R2 again** (on 2026-12-01 it took two). **Never start
while `/lowcmd` is active.** Lower the robot until the feet just touch; rope slack but attached.

### 7. Record `[stack]`, its own terminal
```bash
mkdir -p /workspaces/humanoid/bags && cd /workspaces/humanoid/bags
ros2 bag record -o $(date +%H%M)_<what> /lowstate /lowcmd /joint_states /tf /tf_static /robot_description \
  /livox/lidar /livox/imu /Odometry /path /height_scan /height_scan/points /cmd_vel /cmd_vel/teleop /cmd_vel/nav \
  /walk_controller/state /navigator/state /g1/tilt /g1/velocity /g1/head_camera/color/image_raw/compressed
```
`Ctrl+C` stops it. About 0.5 GB a minute. Errors about `/lf/...` topics are harmless.

### 8. The e-stop: typed, not sent `[stack]`, its own terminal
```bash
ros2 service call /walk_controller/stop std_srvs/srv/Trigger
```
Enter → motors soft (`damp`); the gantry catches the robot. It stays soft until the launch (step 3) is restarted.

### 9. Start
```bash
ros2 service call /walk_controller/start std_srvs/srv/Trigger     # [stack]
```
`wait` → `stand` (2 s) → `walk`. Then `ros2 topic echo /g1/tilt` stays under about 2°, and `ros2 topic hz /lowcmd`
shows ~50 Hz (ours). Watch for a calm stand: any shaking or buzzing, use the e-stop.

### 10. Drive
- **Keyboard** `[stack]` (or a laptop robot shell): `ros2 run teleop keyboard_teleop`. `w`/`s` forward/back,
  `a`/`d` sideways, `q`/`e` turn; **each press adds 0.1**, and letting go does **not** stop: only **`space`** does.
  First try: `w` once, a few steps, `space`. (With the console running, add `--ros-args -p declare_autonomy:=false`.)
- **PS4** (Ubuntu laptop, console without `controller:=false`): OPTIONS unlocks (sticks let go), sticks drive,
  CIRCLE stops.

### 11. Optional: walk to a goal (gantry only, short goals)
```bash
# [stack]: the navigator, on the odometry's frame, slow and without the speed push
ros2 run navigation navigator --ros-args -p map_frame:=odom -p speed_feedback:=false -p max_speed:=0.3
# then a goal 1 m ahead (odom starts at the robot: x forward, y left), or RViz's "2D Goal Pose"
ros2 topic pub --once /goal_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: odom}, pose: {position: {x: 1.0, y: 0.0, z: 0.0}, orientation: {w: 1.0}}}"
ros2 service call /navigator/stop std_srvs/srv/Trigger     # stops it (stands still); any key or stick also does
```

### 12. The height-map policy (GPU only)
Stop (step 8), `Ctrl+C` the launch, and relaunch step 3 with
`policy_type:=rsl_rl_g1_heightmap checkpoint:=/workspaces/humanoid/training/models/g1_open_heightmap/model_10992.pt`.
It waits for `/height_scan` before walking. Repeat steps 5-10. On flat floor it should behave like the flat policy.

**Two policies, switched while walking (blind walker + stairs student).** Relaunch step 3 adding
`stairs_policy_type:=student_v4 stairs_checkpoint:=/workspaces/humanoid/training/models/RPL/student/dagger/student_v4_2500.pt`
(GPU: the student reads `/height_scan`). It starts on the walking policy as usual. While it walks, **TRIANGLE**
(keyboard `2`) switches to the stairs policy from one step to the next, and **SQUARE** (`1`) back; the speed command
carries on, and the teleop status line shows the answer. `ros2 service call /walk_controller/use_stairs
std_srvs/srv/Trigger` does the same; `ros2 topic echo /walk_controller/policy` shows which is active.
- A switch is refused unless the controller is in `walk`; to the student, also unless `/height_scan` is fresh and
  you are commanding at least 0.2 m/s forward. The log warns if a control step takes over 20 ms.
- On the student the tilt limit is 40° (`stairs_max_tilt:=0.7`, rad), not 29°: it leans 30-36° climbing. In
  the sim, switching about 0.5 m before the first riser at 0.4 m/s and climbing at 0.5 m/s worked best.
- On the student, don't stop (CIRCLE / space / sticks released) until you're back on the walker (SQUARE): a zero
  command, or a stale scan (which zeroes it), asks the student to stand still, which it can't do reliably.
- The student barely trained on standing still and on less than 0.2 m/s forward: **switch while walking forward**
  (0.3-0.5 m/s) and keep it moving. Sim first: `scenario:=course_teleop_stairs`.

### 13. Shut down
1. E-stop (step 8); Safety puts the robot in damping on the remote.
2. `Ctrl+C` the recording, the driving, then the launch.
3. Copy the recordings to your laptop. Setup A: `scp -r unitree@192.168.123.164:~/humanoid/bags .`.
   Setup B: they're in `~/humanoid/bags`; run `sudo chown -R $USER:$USER ~/humanoid/bags` (written as root).

**Restarting after a stop** (the controller stays soft): `Ctrl+C` the launch, relaunch (step 3, robot still), check
`/lowcmd` (step 6), start (step 9).

---

## Part 5. Checking what the robot is doing

All `[stack]` (or any robot shell):
```bash
ros2 topic echo /walk_controller/state         # wait | stand | walk | damp
ros2 topic echo /g1/tilt                       # degrees from upright
ros2 topic echo /g1/velocity                   # measured walking speed
ros2 topic echo /cmd_vel                       # the speed command the controller gets
ros2 topic echo /navigator/state               # idle | following | arrived | stopped | lost
ros2 topic info -v /lowcmd                     # who is sending motor commands (only us after start)
ros2 topic echo /lowstate --field tick         # counts up by 1: messages aren't duplicated
ros2 run tf2_ros tf2_echo odom pelvis          # where the robot is, from the odometry
ros2 node list ; ros2 topic list               # what's running
ros2 bag info <bag>                            # what a recording holds
```

---

## Part 6. When something doesn't work

| Symptom | Likely cause | Fix |
|---|---|---|
| `ping` fails | cable, or the laptop's address | `ip -br addr` (Mac/Windows: network settings); try another port on the robot |
| `ssh` refused | wrong address or password | `123` or `Unitree0408`; find addresses with `arp -a` after the pings |
| `/lowstate` silent | Wi-Fi on; the CycloneDDS file has another address; shell not a robot shell; laptop container started without `ROS_DOMAIN_ID_HUMANOID=0 ROS_DISCOVERY_RANGE=SUBNET` | fix it, then for the container `docker compose ... down` and `up -d` again |
| `/livox/lidar` silent | the LiDAR sends to another computer; wrong `"ip"`; something else holds it | Part 2's settings, rebuild `livox_ros_driver2`; on the Jetson `sudo ss -ulnp \| grep 56` |
| No `/Odometry` | no LiDAR, or FAST-LIO crashed | its lines in the launch output |
| No `/height_scan` | no GPU / CuPy | 3.3's GPU check; use the flat policy |
| No camera topics (setup A) | camera not found or busy | `lsusb \| grep -i intel`; `sudo lsof /dev/video*` |
| `/lowcmd` ~1000 Hz before our start | Unitree's controller still on | L2 + R2 again; check it prints nothing. **Don't start** |
| `start` says `no /lowstate yet` | robot not heard | fix `/lowstate` first |
| Robot shakes or kicks | gains, joint order, IMU | **e-stop**; redo the joint check (step 5); keep the recording |
| Robot goes limp by itself | `/lowstate` gap over 0.1 s (cable; busy computer), tilt past 29°, or a waist or arm joint over 15 rad/s (flailing) | the launch output says which |
| Keys do nothing | typed at the shell, not in `keyboard_teleop` | run `ros2 run teleop keyboard_teleop` and click into that terminal |
| `Package 'teleop' not found` | not a robot shell | open one (3.2 / 3.3) |
| Laptop container won't start: "could not select device driver" | `gpus: all` without an NVIDIA GPU | remove it (3.2) |
| RViz: "could not connect to display" | windows not allowed | `xhost +local:root` on the laptop |
| RViz: "message too old" / extrapolation | the laptop's and Jetson's clocks differ | compare `date` on both; set the laptop's |
| Foxglove can't connect | launched without `foxglove:=true`, or wrong address | step 3 / step 4 |
| Recordings have a lock icon | written by root in the container | `sudo chown -R $USER:$USER ~/humanoid/bags` |
| Livox driver `exit code -11` on Ctrl+C | it crashes on shutdown | harmless |

---

## Part 7. Reference

### Topics
| Topic | Type | Rate | What |
|---|---|---|---|
| `/lowstate` | `unitree_hg/LowState` | ~1 kHz | robot → us: 29 joints, pelvis IMU, the Unitree remote (`wireless_remote`), `tick` |
| `/lowcmd` | `unitree_hg/LowCmd` | 50 Hz (ours) | us → robot: per motor target, stiffness, + checksum. The robot ignores it if the checksum or `mode_machine` (copied from `/lowstate`) is wrong |
| `/joint_states` | `sensor_msgs/JointState` | 50 Hz | from `joint_state_bridge` |
| `/livox/lidar`, `/livox/imu` | Livox `CustomMsg`, `Imu` | 10, 200 Hz | Livox driver |
| `/Odometry`, `/path` | `Odometry`, `Path` | 10 Hz | FAST-LIO |
| `/cloud_registered`, `/Laser_map` | `PointCloud2` | 10 Hz | FAST-LIO, for viewing |
| `/cloud_self_filtered` | `PointCloud2` | 10 Hz | the scan without the robot's body → elevation map |
| `/height_scan` | `Float32MultiArray` (693) | 50 Hz | ground heights around the feet → height-map policy |
| `/height_scan/points`, `/observed_share`, `/feet_share` | | | the scan as points; how much the map really saw |
| `/cmd_vel/teleop`, `/cmd_vel/nav`, `/cmd_vel` | `Twist` | 20 Hz | keyboard/PS4, navigator, the one passed on to the controller |
| `/goal_pose` | `PoseStamped` | | a goal for the navigator |
| `/walk_controller/state`, `/navigator/state` | `String` | on change | |
| `/g1/tilt`, `/g1/velocity` | `Float32`, `TwistStamped` | | from `robot_status` |
| `/g1/head_camera/color/image_raw/compressed` | `CompressedImage` | 15 Hz | head camera (setup A) |

Services (`std_srvs/Trigger`): `/walk_controller/start`, `/walk_controller/stop`, `/navigator/start`, `/navigator/stop`.

### Speed limits
What the policies were trained on: forward −0.5 to 1.0 m/s, sideways ±0.5 m/s, turning ±0.5 rad/s.
The navigator asks for at most `max_speed` (default 0.5 m/s).

### Files that set up the robot side
| File | Sets |
|---|---|
| `ros2_ws/src/bringup/launch/g1.launch.py` | the whole stack; the camera's settings |
| `docker/compose.robot.yaml`, `docker/Dockerfile.robot`, `docker/cyclonedds_robot.xml` | setup A's container: domain 0, CycloneDDS on the wired network, GPU |
| `docker/compose.linux.yaml` + your `cyclonedds_laptop.xml`, `robot_env.sh` | the laptop's container |
| `ros2_ws/src/perception/livox_ros_driver2/config/MID360_config.json` | the LiDAR's address and where it sends |
| `ros2_ws/src/perception/fast_lio/config/mid360.yaml` | FAST-LIO (e.g. it ignores everything within 0.5 m of the LiDAR) |

### Things learned on the robot
- `/lowstate` arrives at 1 kHz; our controller still sends a steady 50 Hz (99% of messages within 24 ms).
- Debug mode can take two L2 + R2: always check `/lowcmd` is silent.
- A 6 s cable pull: everything came back by itself.
- The Unitree remote isn't readable by our stack yet: `ros2 run teleop unitree_remote_joy` (with `gamepad_teleop`)
  is written but untested. In debug mode, Unitree's own remote combinations may not work either.
