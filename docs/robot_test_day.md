# First test on the real G1: step by step

Goal of the first day: **confirm that every piece talks to the real robot correctly, without putting the robot at
risk.** Walking is a bonus. Go in order; each step has a **Pass** check. If a step fails, fix it or stop there:
a day that ends at step 5 with good notes and rosbags is a good day.

Our controller sends **nothing** to the motors until someone calls `/walk_controller/start`. Everything before
Part F only *reads* from the robot.

Where things run:

```
 Laptop (Mac/Windows/Linux) ── Ethernet ──► G1's network port (192.168.123.x)
   Foxglove app (watching)                  ├─ Jetson 192.168.123.164: our whole stack, in Docker
   SSH terminals (typing commands)          ├─ Unitree's motor computer 192.168.123.161 (/lowstate, /lowcmd)
                                            └─ Mid-360 LiDAR 192.168.123.120
```
The addresses are Unitree's usual ones. Part B checks them on your robot.

---

## Part A. Before you go (30 min)

**People** (at least three):
| Role | Job |
|---|---|
| **Safety** | Holds the Unitree remote, knows how to put the robot in damping (motors soft) and does nothing else. Has used the G1 before. |
| **Gantry** | Handles the hoist / gantry rope; the robot is always hanging or caught by it. |
| **Operator** | Laptop: types the commands below, watches Foxglove. |
| Notes (optional) | Fills in the log (Part H) and films with a phone. |

Agree on one stop word. Anyone says it: Safety puts the robot in damping, Operator runs the stop command.

**Bring:**
- The G1, charged battery (and the spare), the Unitree remote, the gantry/hoist.
- A laptop, an Ethernet cable, a USB-Ethernet adapter if the laptop has no port.
- The PS4 controller is **not** needed today (it needs ROS on the laptop); we drive with the keyboard over SSH.

**On the laptop, before you go:**
1. Install the **Foxglove** desktop app (https://foxglove.dev/download) and create the free account it asks for.
   (Ubuntu with ROS 2 Jazzy instead? See Part I for RViz.)
2. Have an SSH client: Mac and Windows 10/11 have `ssh` in Terminal / PowerShell already.
3. Get the code: it is on the branch `rodean/initial-testing` on GitHub. The Jetson will clone it (Part C needs
   the Jetson on the internet), or copy it from the laptop (Part C, step 4b): download the branch as a ZIP from
   GitHub now, in case.

---

## Part B. Find the robot on the network and log in (15 min)

Robot: hanging in the gantry, powered on, Unitree's software in its normal state (Safety in charge).

1. **Plug the laptop into the G1's Ethernet port.**
2. **Give the laptop a fixed address on the robot's network:** `192.168.123.222`, mask `255.255.255.0`, no gateway.
   - Mac: System Settings → Network → your Ethernet/USB adapter → Details → TCP/IP → Configure IPv4: Manually.
   - Windows: Settings → Network & Internet → Ethernet → IP assignment: Edit → Manual → IPv4 on.
   - Ubuntu: Settings → Network → Wired → ⚙ → IPv4 → Manual.
3. **Find the computers** (from the laptop):
   ```
   ping 192.168.123.164        # the Jetson (Ctrl+C to stop; Windows stops by itself)
   ping 192.168.123.161        # Unitree's motor computer
   ping 192.168.123.120        # the Mid-360 LiDAR
   ```
   If one doesn't answer, list everything on the network: `arp -a` (after the pings), and look for 192.168.123.x
   entries. Write down the real addresses. **Pass:** the Jetson answers.
4. **Log in to the Jetson:**
   ```
   ssh unitree@192.168.123.164        # Unitree's default password is usually 123
   ```
5. **On the Jetson, note these** (you'll need them):
   ```
   ip -br addr                 # its addresses: the wired one should be 192.168.123.164
   cat /etc/nv_tegra_release   # R36 = JetPack 6 (CUDA 12), R35 = JetPack 5 (CUDA 11)
   df -h ~                     # free disk: need ~15 GB for the image, and room for rosbags
   docker --version            # Docker installed?
   docker info | grep -i runtime   # should list "nvidia"
   ping -c 2 github.com        # internet? (for Part C)
   ```
   No internet: connect the Jetson to Wi-Fi: `sudo nmcli dev wifi connect "<network>" password "<password>"`.
6. **Use tmux for everything on the Jetson**, so a dropped SSH connection doesn't kill what's running:
   ```
   tmux new -s g1          # first time;  after a disconnect: ssh in again, then  tmux attach -t g1
   ```
   tmux basics: `Ctrl+b c` new window, `Ctrl+b n` next window, `Ctrl+b d` detach (leaves things running).

**Pass:** you are logged in to the Jetson, in tmux, and you know its JetPack version and free disk.

---

## Part C. Put our software on the Jetson (30-45 min, mostly waiting)

1. **Get the code:**
   ```
   cd ~ && git clone -b rodean/initial-testing https://github.com/University-of-Toronto-Humanoid-Robotics/humanoid.git
   ```
   (Private repository: GitHub asks for a username and a personal access token as the password.)
   **4b, no internet on the Jetson:** from the laptop, copy the ZIP over and unpack it:
   `scp humanoid.zip unitree@192.168.123.164:~` then on the Jetson `unzip humanoid.zip && mv humanoid-* humanoid`.
2. **If the Jetson's wired address isn't 192.168.123.164 or the LiDAR isn't 192.168.123.120** (Part B), fix them in
   `~/humanoid/docker/cyclonedds_robot.xml` and
   `~/humanoid/ros2_ws/src/perception/livox_ros_driver2/config/MID360_config.json` (`nano <file>`, Ctrl+O, Ctrl+X).
3. **Build the image** (20-30 min the first time). `docker compose` missing? Try `docker-compose` (older Docker), or
   `sudo apt install docker-compose-plugin`. Docker needs `sudo` if you get "permission denied".
   ```
   cd ~/humanoid/docker
   docker compose -f compose.robot.yaml build                       # JetPack 6 (R36)
   CUPY=cupy-cuda11x docker compose -f compose.robot.yaml build     # JetPack 5 (R35) instead
   ```
4. **Start the container and build our workspace in it** (10-20 min):
   ```
   docker compose -f compose.robot.yaml up -d
   docker compose -f compose.robot.yaml exec robot bash
   cd ros2_ws && colcon build --symlink-install && source install/setup.bash
   ```
5. **Check the GPU works for the elevation map** (inside the container):
   ```
   python3 -c "import cupy; print(cupy.arange(3).sum(), cupy.cuda.runtime.getDeviceProperties(0)['name'])"
   ```
   **Pass:** prints `3` and the GPU's name. If it fails: the elevation map won't run; you can still do Parts D-F
   with the **flat policy** (no map needed). Note the error.

Every new tmux window needs a shell in the container: `cd ~/humanoid/docker && docker compose -f
compose.robot.yaml exec robot bash`. Inside it, ROS is already sourced and `ROS_DOMAIN_ID=0` / CycloneDDS are set.

---

## Part D. Perception, no policy running (30 min)

**1. Is the robot talking to us?** (container shell)
```
ros2 topic hz /lowstate          # Pass: about 500 Hz. Ctrl+C to stop.
```
Nothing? The DDS settings are wrong (Part J). Don't go further until this works.

**2. Start our stack.** The controller loads but stays in `wait`: it sends nothing until Part F.
```
ros2 launch bringup g1.launch.py sim:=false rviz:=false foxglove:=true \
  policy_type:=rsl_rl_g1_flat \
  checkpoint:=/workspaces/humanoid/training/models/g1_walk/model_12400.pt
```
**Keep the robot still for 5 s after launching:** the odometry levels itself on the first second of IMU data.
Watch the output for red `ERROR` lines and note them.

**3. Check each piece** (a second tmux window, container shell). Pass values:
```
ros2 topic hz /livox/lidar           # ~10 Hz   LiDAR
ros2 topic hz /livox/imu             # ~200 Hz  LiDAR's IMU
ros2 topic hz /Odometry              # ~10 Hz   FAST-LIO
ros2 topic hz /joint_states          # ~50 Hz
ros2 topic hz /height_scan           # ~50 Hz   the policy's terrain scan (needs the elevation map)
ros2 topic echo --once /height_scan/observed_share   # share of the scan the map has seen: rises above 0.5
ros2 topic hz /g1/head_camera/depth/color/points     # ~15 Hz  RealSense (shown only, not used by the map)
ros2 run tf2_ros tf2_echo odom pelvis                # the robot's pose; stays put while the robot is still
ros2 topic echo /walk_controller/state               # "wait"
```

**4. Watch it in Foxglove** (laptop): Open connection → Foxglove WebSocket → `ws://192.168.123.164:8765`.
Add panels:
- **3D**: Display frame `odom`. Turn on: the robot model (`/robot_description`), `/cloud_self_filtered` (the
  LiDAR's scan without the robot's body; `/livox/lidar` itself is in Livox's own format, which Foxglove can't draw),
  `/cloud_registered` (scans placed in the world), `/height_scan/points` (what the policy sees),
  `/Odometry`, `/path`. Set point size ~2-3.
- **Image**: `/g1/head_camera/color/image_raw/compressed`.
- **Plot**: `/g1/tilt.data`, `/height_scan/observed_share.data`, `/height_scan/feet_share.data`.
- **Raw Messages**: `/walk_controller/state`.
Over the cable the point clouds are fine; on Wi-Fi turn the clouds off and keep `/height_scan/points` and `/Odometry`.

**5. The joint check** (most important check of the day). Safety puts the robot in **damping** (soft motors).
Gently move **one joint at a time** by hand: bend the left knee, lift the right arm forward, turn the waist.
**Pass:** the robot model in Foxglove moves the **same joint the same way**. Do 3-4 joints per side.
A joint that moves the wrong way or the wrong joint moving = stop here (the policy would kick); note which.

**6. IMU check:** tilt the robot slightly forward on the gantry. **Pass:** `/g1/tilt` rises; the model in
Foxglove tilts forward too.

**7. Odometry check:** move the robot ~1 m on the gantry (or carry it), turn it, bring it back to the start.
**Pass:** `/path` follows the motion and ends within a few cm of the start; the robot model doesn't jump or drift
while still.

**8. Height map check:** robot standing (or held) on flat floor. **Pass:** `/height_scan/points` is a flat sheet
around the feet, at the floor; no bumps where the legs are. Put a box or a board in front: it appears as a raised
patch in the right place.

**Record all of Part D** (Part G): start a bag before step 5, stop it after step 8.

---

## Part E. Switch the robot to our control (5 min)

Unitree's own walking controller must be **off**, or it and ours both command the motors.
Unitree's deployment guide does it like this (confirm with Safety, who knows this robot):
1. Robot hanging in the gantry, in Unitree's zero-torque / damping state.
2. On the Unitree remote: **L2 + R2** → "debug mode" (Unitree's controller stops commanding the motors).
3. Feet just touching the floor, gantry rope slack but attached.

---

## Part F. With the policy (30 min)

**Ready in a terminal (container shell) before every start — the "limp" command:**
```
ros2 service call /walk_controller/stop std_srvs/srv/Trigger
```
After a stop the controller stays limp until you restart the launch (Ctrl+C in its window, launch again).

**1. Stand, flat policy** (the launch from Part D, already running):
- Start a bag (Part G).
- `ros2 service call /walk_controller/start std_srvs/srv/Trigger`
- It eases into the standing pose over 2 s, then the policy holds it. Watch 20-30 s.
- **Pass:** calm stand, no shaking, no buzzing, no sudden kick. Then the stop command (it goes limp: gantry!).
- Anything odd: stop, note it, look at the bag before trying again.

**2. Walk in place, then a few steps** (only if 1 passed cleanly):
- Restart the launch, start the controller, let it stand.
- Drive with the keyboard (a new tmux window, container shell):
  ```
  ros2 run teleop keyboard_teleop
  ```
  `w`/`s` forward/back, `a`/`d` sideways, `q`/`e` turn — each press adds one step of speed; `space` stops.
  Its status line shows what the robot actually does (speed, tilt).
- One small press of `w` (slow forward), a few steps, `space`. Then turns with `q`/`e`. Gantry follows.
- **Pass:** it walks where it's told and stops on `space`.

**3. The height-map policy** (only if the elevation map passed Part D-8):
```
ros2 launch bringup g1.launch.py sim:=false rviz:=false foxglove:=true \
  policy_type:=rsl_rl_g1_heightmap \
  checkpoint:=/workspaces/humanoid/training/models/g1_open_heightmap/model_10992.pt
```
It waits for `/height_scan` before standing. Same as steps 1-2: stand, then a few steps on flat floor.
On flat ground it should look like the flat policy; if it's worse, suspect the height scan.

**4. Optional, last:** navigator to a clicked goal (needs `ros2 run navigation navigator --ros-args -p
map_frame:=odom -p speed_feedback:=false -p max_speed:=0.3`, and a goal on `/goal_pose` in frame `odom`). Skip it
on the first day unless everything above was perfect.

---

## Part G. Record everything (rosbags)

A rosbag records the topics to a file, so tonight we can replay the day in the sim and RViz and debug it.
**Record every run** from Part D-5 on. On the Jetson (container shell, its own tmux window), with a name that says
what the run is:
```
cd /workspaces/humanoid/bags 2>/dev/null || mkdir -p /workspaces/humanoid/bags && cd /workspaces/humanoid/bags
ros2 bag record -o $(date +%H%M)_stand_flat \
  /lowstate /lowcmd /joint_states /tf /tf_static /robot_description \
  /livox/lidar /livox/imu /Odometry /path \
  /elevation_mapping_node/elevation_map_raw /cloud_self_filtered /height_scan /height_scan/points /height_scan/observed_share \
  /height_scan/feet_share /cmd_vel /cmd_vel/teleop /cmd_vel/nav /walk_controller/state /g1/tilt /g1/velocity \
  /g1/head_camera/color/image_raw/compressed /g1/head_camera/color/camera_info
```
Ctrl+C stops it. About 0.5 GB per minute (mostly the LiDAR): check `df -h /` now and then.
Bags are in `~/humanoid/bags` on the Jetson. Copy them to the laptop at the end:
```
scp -r unitree@192.168.123.164:~/humanoid/bags .        # on the laptop
```
Also film every run with a phone; say the bag's name at the start of the video.

---

## Part H. The log (one line per run)

| Time | Part/step | Policy | What we did | What happened | Bag name |
|---|---|---|---|---|---|
| | | | | | |

Write down every surprise, error message and number (Hz values, drift), even if it seems minor.

---

## Part I. With an Ubuntu laptop instead (RViz)

Ubuntu 24.04 with ROS 2 Jazzy, or our dev Docker image (`docker/compose.linux.yaml`):
```
export ROS_DOMAIN_ID=0 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
# dev image: ROS_DOMAIN_ID_HUMANOID=0 ROS_DISCOVERY_RANGE=SUBNET docker compose -f compose.linux.yaml up -d
rviz2 -d ros2_ws/src/bringup/rviz/perception.rviz
```
The laptop must be on the wired 192.168.123.x network (the Jetson's DDS only uses that one). With it you can also
use the PS4 controller: `ros2 run joy game_controller_node` and `ros2 run teleop gamepad_teleop`
(OPTIONS unlocks, CIRCLE stops). Clocks: if RViz says messages are too old, the laptop's and Jetson's clocks
differ: `date` on both; set the laptop's to match.

---

## Part J. When something doesn't work

| Symptom | Likely cause | Try |
|---|---|---|
| `ping` fails | laptop address / cable | Recheck Part B-2; try another port on the robot; `arp -a` |
| `ssh` refused | wrong address/user | `arp -a` for the addresses; ask whoever set up the robot |
| `/lowstate` silent | DDS domain / interface | `echo $ROS_DOMAIN_ID` (0); the address in `docker/cyclonedds_robot.xml` = the Jetson's wired one (`ip -br addr`) |
| No `/livox/lidar` | LiDAR addresses | `ping 192.168.123.120`; fix `MID360_config.json` (Part C-2), `colcon build --packages-select livox_ros_driver2`; another program using the LiDAR: `ss -ulnp \| grep 56` |
| No `/Odometry` | no LiDAR, or FAST-LIO crashed | its lines in the launch output |
| No `/height_scan` | elevation map (GPU/CuPy) | Part C-5; use the flat policy |
| No camera topics | RealSense not found | `rs-enumerate-devices` (or `lsusb`); not needed for walking today |
| Foxglove can't connect | bridge not running / address | launched with `foxglove:=true`? `ws://192.168.123.164:8765`; laptop on the wired network |
| `/walk_controller/start` says "no /lowstate yet" | as above | fix `/lowstate` first |
| Robot shakes / kicks | gains, joint order, IMU | **stop**; compare the joint check (D-5); keep the bag |
| Goes limp by itself | `/lowstate` gap > 0.1 s or tipped over | the controller's log line says which |
