# Bringing up our stack on a Unitree G1, end to end

How our software runs the real G1, what each step does, and how to repeat it on **any** G1. Two setups:

| | **Setup 1: laptop only** | **Setup 2: Jetson + laptop** (the target) |
|---|---|---|
| Status | ✅ Tested 2026-12-01 ([test_day_2026-12-01.md](test_day_2026-12-01.md)) | ⏳ Not yet run on a robot |
| Where the robot stack runs | the laptop (dev Docker image) | the G1's Jetson (robot Docker image) |
| Elevation map / height-map policy | only if the laptop has an NVIDIA GPU | ✅ the Jetson's GPU |
| RealSense head camera | ❌ (it's plugged into the Jetson) | ✅ |
| Operator console | ✅ without camera | ✅ with camera |
| A cable pull | the controller goes limp after 0.1 s | the robot keeps control; only the operator's view is lost |

Setup 1 is for bring-up and debugging. **Setup 2 is how the robot should run:** everything that keeps it safe runs
on the robot ([operator-station.md](decisions/operator-station.md)).

---

## 1. The system in one picture

```
                         G1 robot network 192.168.123.0/24 (Ethernet port on the robot)
 ┌──────────────────────────────────────────────────────────────────────────────────────────────┐
 │ Unitree motor computer .161   publishes /lowstate (1 kHz: joints, IMU, remote)               │
 │                               obeys     /lowcmd   (target angle + stiffness per motor)        │
 │ Mid-360 LiDAR .120            sends UDP point/IMU packets to the address in MID360_config.json│
 │ Jetson .164                   RealSense D435i on its USB; runs our robot stack in Setup 2     │
 │ Laptop (any free .x)          runs the robot stack in Setup 1; the console/RViz in both       │
 └──────────────────────────────────────────────────────────────────────────────────────────────┘
```

**Two kinds of traffic:**
- **ROS 2 / DDS.** `/lowstate` and `/lowcmd` come from Unitree's software as plain DDS on **domain 0** with
  **CycloneDDS**. Every ROS node that talks to the robot must use the same domain and DDS, on the wired interface.
- **LiDAR UDP.** The Mid-360 doesn't use ROS: it pushes packets to **one** host address. Whichever computer runs the
  Livox driver must be that address.

### What the robot stack is (`ros2 launch bringup g1.launch.py sim:=false ...`)

| Node | In → out | Needed for |
|---|---|---|
| Livox driver | LiDAR UDP → `/livox/lidar` (10 Hz), `/livox/imu` (200 Hz) | odometry, map |
| RealSense driver | USB camera → `/g1/head_camera/color/image_raw/compressed`, depth cloud | console video (and RViz) |
| `joint_state_bridge` | `/lowstate` → `/joint_states` (50 Hz) | robot model, TF |
| `robot_state_publisher` | URDF + joints → TF of every link | everything spatial |
| `gravity_align` | first 1 s of LiDAR IMU → `odom` levelled with gravity | **robot still for 5 s at launch** |
| FAST-LIO | LiDAR + IMU → `/Odometry`, `/cloud_registered`, map | where the robot is |
| `self_filter` | removes the robot's own body from the scan → `/cloud_self_filtered` | elevation map |
| Elevation map (CuPy, **CUDA GPU**) | `/cloud_self_filtered` → terrain grid | height-map policy |
| `height_scan` | grid → `/height_scan` (693 heights around the feet) | height-map policy |
| `walk_controller` | `/lowstate` (+ `/height_scan`) + `/cmd_vel` → `/lowcmd` (50 Hz) | **the motors** |
| `cmd_vel_mux` | `/cmd_vel/teleop` or `/cmd_vel/nav` → `/cmd_vel` | one driver at a time |
| `robot_status` | → `/g1/tilt`, `/g1/velocity` | console, teleop status line |
| RViz (`rviz:=true`) / foxglove_bridge (`foxglove:=true`) | | watching |

By default the elevation map uses **only the LiDAR**. The camera's depth goes in only with `depth_in_map:=true`,
which was worse in the sim.

### What the policies read
- **Flat** (`rsl_rl_g1_flat`, `g1_walk/model_12400.pt`): 98 numbers from `/lowstate` + the speed command. No
  LiDAR, map or camera. Flat floor only.
- **Height-map** (`rsl_rl_g1_heightmap`, `g1_open_heightmap/model_10992.pt`): the same + the 693-point `/height_scan`.
  It stands but won't walk until the scan arrives.

### The controller's states (`/walk_controller/state`)
```
 wait ──start──► stand (2 s ease-in) ──► walk (policy in charge; zero command = stand still)
   any state ──stop / no /lowstate for 0.1 s / tipped over──► damp (motors soft) ── stays until relaunch
```
In `wait` it publishes **nothing** on `/lowcmd`. With no `/cmd_vel` for 0.5 s it stands still.

---

## 2. Per-robot settings: the only things that change between G1s

Find them once per robot (section 3, step 2) and set them in these files:

| Setting | Factory default | File(s) |
|---|---|---|
| LiDAR address | `192.168.123.120` (some units `.20`) | `ros2_ws/src/perception/livox_ros_driver2/config/MID360_config.json` → `"ip"` |
| Where the LiDAR sends data | the computer running the Livox driver | same file → the four `*_data_ip` / `push_msg_ip` |
| Interface DDS uses | that computer's wired address | Laptop: `docker/cyclonedds_laptop.xml`. Jetson: `docker/cyclonedds_robot.xml` |
| Jetson address | `192.168.123.164` | `docker/cyclonedds_robot.xml` |
| JetPack (Setup 2) | R35 = JetPack 5 / R36 = JetPack 6 | build argument `CUPY=` (section 5) |

After editing `MID360_config.json`, rebuild that package: `colcon build --packages-select livox_ros_driver2`.

**Rule:** the Livox driver and `walk_controller` run on **exactly one** computer. Two robot-side launches means two
controllers on `/lowcmd`.

---

## 3. Setup 1: laptop only (tested)

### One-time laptop preparation
1. Ubuntu, Docker Engine, the repo cloned to `~/humanoid`.
2. **No NVIDIA GPU?** Remove `gpus: all` from `docker/compose.linux.yaml` (local change, don't commit). No elevation
   map then: flat policy only.
3. Build the image: `cd ~/humanoid/docker && docker compose -f compose.linux.yaml build` (30-60 min).
4. Create `docker/cyclonedds_laptop.xml` (with the laptop's wired address) and `docker/robot_env.sh`:
   ```
   export ROS_DOMAIN_ID=0
   export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
   export CYCLONEDDS_URI=file:///workspaces/humanoid/docker/cyclonedds_laptop.xml
   source /opt/ros/jazzy/setup.bash
   source /workspaces/humanoid/ros2_ws/install/setup.bash
   ```
5. Power settings: suspend and screen lock off.

### Every session

**1. Network.** Wi-Fi off. Wired IPv4 manual: a free `192.168.123.x` (we used `.186`), mask `255.255.255.0`, no
gateway. Check with `ip -br addr`.

**2. Find the robot's addresses** (first time on a robot):
```
ping -c 2 192.168.123.161      # motor computer: must answer
ping -c 2 192.168.123.120      # LiDAR (or .20; or: sudo tcpdump -i any -n udp port 56000 -c 3)
ping -c 2 192.168.123.164      # Jetson
```
Set `MID360_config.json`: `"ip"` = the LiDAR, the four data addresses = **the laptop**.

**3. Start the container** on the robot's domain (the defaults keep it off robots on purpose):
```
xhost +local:root
cd ~/humanoid/docker
ROS_DOMAIN_ID_HUMANOID=0 ROS_DISCOVERY_RANGE=SUBNET docker compose -f compose.linux.yaml up -d
```
**A robot shell** (repeat for each terminal):
```
cd ~/humanoid/docker && docker compose -f compose.linux.yaml exec dev bash
source /workspaces/humanoid/docker/robot_env.sh
```
First time, or after a `git pull`: `cd /workspaces/humanoid/ros2_ws && colcon build --symlink-install`. If CMake
complains the cache directory differs, delete `build/ install/ log/` (made outside the container) and build again.

**4. Is the robot heard?** `ros2 topic hz /lowstate` → about **1 kHz**. Nothing → Wi-Fi, address, `robot_env.sh`, or
the container started without the two settings.

**5. Launch the robot stack.** Robot in the gantry, **still for 5 s**:
```
ros2 launch bringup g1.launch.py sim:=false policy_type:=rsl_rl_g1_flat \
  checkpoint:=/workspaces/humanoid/training/models/g1_walk/model_12400.pt
```
Expected errors: RealSense "no devices found", and without a GPU the elevation map dies. Check:
```
ros2 topic hz /livox/lidar      # ~10      ros2 topic hz /Odometry       # ~10
ros2 topic hz /livox/imu        # ~200     ros2 topic hz /joint_states   # ~50
ros2 topic echo --once /walk_controller/state    # wait
```

**6. Perception checks** (first time on a robot, or after any change): the joint check, the tilt check and the cable
check in [robot_test_day_laptop.md](robot_test_day_laptop.md) Part D.

**7. Hand the motors over: debug mode.** Safety, on the Unitree remote: robot in damping, **L2 + R2**. Then **verify**:
```
ros2 topic hz /lowcmd           # must print NOTHING (0 Hz)
```
Still ~1 kHz → Unitree's controller is still sending stiff commands: repeat L2 + R2. **Never start with `/lowcmd`
already active.** (2026-12-01: the first L2 + R2 didn't take.)

**8. Record:**
```
mkdir -p /workspaces/humanoid/bags && cd /workspaces/humanoid/bags
ros2 bag record -o $(date +%H%M)_<run> /lowstate /lowcmd /joint_states /tf /tf_static /livox/lidar /livox/imu \
  /Odometry /cmd_vel /cmd_vel/teleop /walk_controller/state /g1/tilt /g1/velocity
```

**9. Start.** Feet just touching the floor, rope slack. Have the stop command typed in another shell:
```
ros2 service call /walk_controller/stop std_srvs/srv/Trigger      # e-stop: damp until relaunch
ros2 service call /walk_controller/start std_srvs/srv/Trigger     # wait -> stand -> walk
```

**10. Drive**, with one of these:
- Keyboard: `ros2 run teleop keyboard_teleop`. `w/s a/d q/e` add 0.1 per press; **`space` stops** (releasing a key
  doesn't).
- PS4 + console: `ros2 launch teleop console.launch.py`. OPTIONS unlocks, sticks drive, CIRCLE stops.
- Console with keyboard: `ros2 launch teleop console.launch.py controller:=false`, plus
  `ros2 run teleop keyboard_teleop --ros-args -p declare_autonomy:=false`.

**11. Shut down.** Stop command → Safety puts the robot in damping → Ctrl+C the bag and the launch →
`docker compose -f compose.linux.yaml down` → `sudo chown -R $USER:$USER ~/humanoid/bags`.

---

## 4. Setup 2: robot stack on the Jetson, console on the laptop (the next step)

```
 Jetson (robot image, compose.robot.yaml)                    Laptop (dev image, compose.linux.yaml)
   g1.launch.py sim:=false rviz:=false                         console.launch.py (camera, lights, PS4)
   Livox, RealSense, FAST-LIO, elevation map (GPU),            RViz (optional)
   walk_controller, cmd_vel_mux, robot_status                  nothing else robot-side
            └───────── same wired network, domain 0, CycloneDDS ─────────┘
```
This gives the elevation map (Jetson GPU), the camera (Jetson USB) and the console, with the laptop sending only
`/cmd_vel/teleop` and buttons.

### 4.1 Survey the Jetson (15 min, read-only)
```
ssh unitree@192.168.123.164                 # password usually 123 or Unitree0408
cat /etc/nv_tegra_release                   # R35 = JetPack 5 (CUDA 11), R36 = JetPack 6 (CUDA 12)
ip -br addr                                 # wired address (expect .164)
df -h /                                     # need ~15 GB + room for bags
docker --version; docker info | grep -i runtime   # Docker, and "nvidia" listed
ping -c 2 github.com                        # internet, for the build
lsusb | grep -i intel                       # the RealSense is visible
sudo lsof /dev/video* 2>/dev/null           # is something of Unitree's already using the camera?
ps aux | grep -iE "ros|realsense|livox|python" | grep -v grep   # Unitree/old programs that hold sensors or DDS
```
The Jetson's own ROS (Foxy/Noetic) doesn't matter: our image brings ROS 2 Jazzy. **Don't run the Jetson's own ROS
nodes on domain 0 at the same time.**

### 4.2 Install our stack on the Jetson (45-60 min, mostly waiting)
```
cd ~ && git clone https://github.com/university-of-toronto-humanoid-robotics/humanoid.git   # or scp a ZIP
cd ~/humanoid/docker
# check: cyclonedds_robot.xml = the Jetson's wired address; MID360_config.json "ip" = the LiDAR and the four data
#        addresses = 192.168.123.164 (the repo's default: the LiDAR now sends to the Jetson, not the laptop)
docker compose -f compose.robot.yaml build                      # JetPack 6
CUPY=cupy-cuda11x docker compose -f compose.robot.yaml build    # JetPack 5 instead
docker compose -f compose.robot.yaml up -d
docker compose -f compose.robot.yaml exec robot bash
cd ros2_ws && colcon build --symlink-install && source install/setup.bash
python3 -c "import cupy; print(cupy.arange(3).sum(), cupy.cuda.runtime.getDeviceProperties(0)['name'])"
```
**Pass:** the last line prints `3` and the GPU's name. That's the elevation map's requirement.

Work in `tmux` on the Jetson (`tmux new -s g1`; after a dropped SSH: `tmux attach -t g1`).

### 4.3 Bring it up in stages
Each stage has to pass before the next. **The laptop runs no `g1.launch.py` in Setup 2.**

| Stage | On the Jetson (container shell) | On the laptop (robot shell) | Pass |
|---|---|---|---|
| A. Robot heard | `ros2 topic hz /lowstate` | `ros2 topic hz /lowstate` | ~1 kHz on **both** (DDS crosses machines) |
| B. Camera alone | `ros2 launch realsense2_camera rs_launch.py camera_namespace:=g1 camera_name:=head_camera` | `ros2 topic hz /g1/head_camera/color/image_raw/compressed` | ~15 Hz on the laptop |
| C. Full stack, flat | `ros2 launch bringup g1.launch.py sim:=false rviz:=false policy_type:=rsl_rl_g1_flat checkpoint:=/workspaces/humanoid/training/models/g1_walk/model_12400.pt` | RViz: `rviz2 -d /workspaces/humanoid/ros2_ws/src/bringup/rviz/perception.rviz` | D-3 rates; `/height_scan` ~50 Hz; `/height_scan/observed_share` > 0.5 |
| D. Height map | (C running) | RViz: `/height_scan/points` | a flat sheet at the floor; a box shows up as a raised patch |
| E. Console | (C running) | `ros2 launch teleop console.launch.py` (or `controller:=false` + keyboard) | camera live; robot link, camera, walking lights green |
| F. Repeat the joint, tilt, cable checks | | | as in Setup 1. **The cable check now means the robot keeps its state** |
| G. Debug mode + `/lowcmd` 0 Hz, start, stand | `ros2 service call /walk_controller/start ...` | console | calm stand, flat policy |
| H. Height-map policy | relaunch with `policy_type:=rsl_rl_g1_heightmap checkpoint:=.../g1_open_heightmap/model_10992.pt` | console | stands, walks on flat floor like the flat policy |

Start and stop can be called from either machine. Have the stop command ready on both.

### 4.4 Known risks for Setup 2
| Risk | What to check |
|---|---|
| JetPack 5 (Ubuntu 20.04) with a 24.04 container: CuPy may not find a matching CUDA | 4.2's CuPy line. Fallback: flat policy on the Jetson still gives the camera and console |
| Unitree's own software holds the RealSense or the LiDAR | 4.1's `lsof` / `ps`; for the LiDAR `sudo ss -ulnp \| grep 56` |
| The Jetson's Wi-Fi taken by DDS | `cyclonedds_robot.xml` pins the wired address |
| Clocks differ: RViz "message too old" | `date` on both. The console uses arrival time, so it doesn't care |
| Bags fill the Jetson's disk (0.5 GB/min) | record only what's needed; copy off with `scp -r unitree@192.168.123.164:~/humanoid/bags .` |
| The odometry failed its move-and-return check (2026-12-01) | not needed for standing or teleop; fix before the navigator or localizer |

---

## 5. Troubleshooting (both setups)
| Symptom | Cause | Fix |
|---|---|---|
| `/lowstate` silent | Wi-Fi on; wrong address in the CycloneDDS file; shell not sourced; container not on domain 0 | §3 steps 1-3 |
| `/livox/lidar` silent | the LiDAR sends to another machine; wrong `"ip"` | `MID360_config.json`, rebuild `livox_ros_driver2` |
| `/lowcmd` active before our start | Unitree's controller still on | L2 + R2 again; check 0 Hz |
| `Package 'teleop' not found` | shell not inside the container, or `robot_env.sh` not sourced | the three robot-shell lines |
| Container won't start, "could not select device driver" | no NVIDIA GPU or runtime | remove `gpus: all` (laptop) |
| Elevation map process dies | no CUDA/CuPy | Setup 2 on the Jetson, or flat policy |
| Robot goes limp by itself | `/lowstate` gap > 0.1 s, or tipped over | the controller's log line says which |
| Bags can't be moved or deleted | written by root in the container | `sudo chown -R $USER:$USER ~/humanoid/bags` |
