# First test on the real G1, with our stack on an Ubuntu laptop

Our software runs on an **Ubuntu laptop plugged into the robot's Ethernet port** (not on the robot's Jetson). This
guide is complete on its own. (Running on the Jetson instead: [robot_test_day.md](robot_test_day.md).)

**The goal of the first day:** confirm that every piece talks to the real robot correctly, without putting the robot
at risk. Walking is a bonus. Go in order; each step has a **Pass** check. If a step fails, fix it or stop there: a day
that ends after the perception checks, with good notes and rosbags, is a good day.

**Read before write:** our walking controller sends **nothing** to the motors until someone calls
`/walk_controller/start` (Part F). Everything before that only *reads* from the robot.

```
 Ubuntu laptop 192.168.123.222 ── Ethernet ──► G1's network port (192.168.123.x, the robot's own network)
   our whole stack (dev Docker image)           ├─ Unitree's motor computer 192.168.123.161 (/lowstate, /lowcmd)
   RViz, PS4 controller, rosbags                ├─ Mid-360 LiDAR 192.168.123.120 or .20 (Part B checks which)
                                                └─ Jetson 192.168.123.164 (we don't run anything on it; the
                                                   RealSense camera is plugged into it, so we have no head camera)
```
The addresses are Unitree's factory defaults; Part B confirms them on your robot.

**Rules for the day:**
- The robot is **always in the gantry** for anything new.
- **One change at a time.** Something fails: change one thing, retest.
- **Stop at the first surprise** in the perception checks: walking won't be better than what the robot sees.
- **Record a rosbag of every run** (Part G) and **log every run** (Part H).
- The controller talks to the motors **through the Ethernet cable**: secure the cable, never use Wi-Fi for this,
  laptop sleep off.

---

## Part A. Before you go

### People (at least three)
| Role | Job |
|---|---|
| **Safety** | Holds the **Unitree remote**, knows how to put the robot in **damping** (motors go soft: the real emergency stop) and into **debug mode**, has used the G1 before. Does nothing else. |
| **Gantry** | Handles the hoist / gantry rope. The robot is always hanging or caught by it. |
| **Operator** | The laptop: types the commands below, watches RViz, drives. |
| Notes (optional) | Fills in the log (Part H), films every run with a phone. |

Agree on one **stop word**. When anyone says it: Safety puts the robot in damping, the Operator runs the limp
command (Part F).

### Bring
- The G1, a **charged battery** (and the spare), the **Unitree remote**, the gantry/hoist.
- The laptop and its charger, an **Ethernet cable** (a USB-Ethernet adapter if the laptop has no port).
- The **PS4 controller** and its USB cable.
- Tape to mark a clear area around the robot.

### Prepare the laptop (do this before you go: the image build takes 30-60 min)
1. **Get the code:**
   ```
   cd ~ && git clone https://github.com/university-of-toronto-humanoid-robotics/humanoid.git
   # already have it:  cd ~/humanoid && git checkout main && git pull
   ```
2. **Docker** (Docker Engine) installed: the README's "Ubuntu (Docker)" section.
3. **NVIDIA GPU?** Run `nvidia-smi`. It should list a GPU, and the README's NVIDIA Container Toolkit must be
   installed.
   - **With a GPU:** the elevation map runs, so both policies can be tested.
   - **No NVIDIA GPU:** open `docker/compose.linux.yaml` and delete the line `gpus: all` (the container won't start
     otherwise). There will be no elevation map: you test the **flat policy only**.
4. **Build our dev image** (30-60 min):
   ```
   cd ~/humanoid/docker && docker compose -f compose.linux.yaml build
   ```
5. **Point the LiDAR's data at the laptop.** Open
   `~/humanoid/ros2_ws/src/perception/livox_ros_driver2/config/MID360_config.json` and change the **four**
   `"192.168.123.164"` (the Jetson) to `"192.168.123.222"` (the laptop). Leave `"ip"` (the LiDAR's own address)
   for Part B.
6. **Pin ROS to the wired network.** Create the file `~/humanoid/docker/cyclonedds_laptop.xml` with:
   ```xml
   <?xml version="1.0" encoding="UTF-8"?>
   <CycloneDDS xmlns="https://cdds.io/config">
     <Domain Id="any"><General><Interfaces>
       <NetworkInterface address="192.168.123.222"/>
     </Interfaces></General></Domain>
   </CycloneDDS>
   ```
7. **A file with the robot's ROS settings**, so every terminal gets them with one line. Create
   `~/humanoid/docker/robot_env.sh` with:
   ```
   export ROS_DOMAIN_ID=0
   export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
   export CYCLONEDDS_URI=file:///workspaces/humanoid/docker/cyclonedds_laptop.xml
   source /opt/ros/jazzy/setup.bash
   source /workspaces/humanoid/ros2_ws/install/setup.bash
   ```
8. **Build our workspace in the container** (a few minutes):
   ```
   xhost +local:root           # lets the container open windows (RViz); once per login
   cd ~/humanoid/docker
   ROS_DOMAIN_ID_HUMANOID=0 ROS_DISCOVERY_RANGE=SUBNET docker compose -f compose.linux.yaml up -d
   docker compose -f compose.linux.yaml exec dev bash
   # now inside the container:
   cd /workspaces/humanoid/ros2_ws && colcon build --symlink-install
   ```
   **Pass:** it ends with `Summary: ... packages finished` and no `failed`. Type `exit` to leave the container.
9. **Power settings:** Settings → Power: automatic suspend **off**; Privacy → Screen lock **off**.
10. **Practise the terminals:** you'll want 4-5 terminals open, each a shell in the container. Opening one:
    ```
    cd ~/humanoid/docker && docker compose -f compose.linux.yaml exec dev bash
    source /workspaces/humanoid/docker/robot_env.sh
    ```
    Call this **"a robot shell"** below.

---

## Part B. Connect to the robot (10 min)

Robot hanging in the gantry, powered on, Unitree's own software in its normal state (Safety in charge).

1. **Turn off the laptop's Wi-Fi.** With two networks, ROS may talk on the wrong one and never hear the robot.
2. **Plug the laptop into the G1's Ethernet port.** Settings → Network → Wired → ⚙ → IPv4 → **Manual**:
   address `192.168.123.222`, netmask `255.255.255.0`, gateway empty. Apply, then switch the wired connection
   off and on. Check: `ip -br addr` shows `192.168.123.222` on the wired interface.
3. **Find the computers** (a normal terminal on the laptop):
   ```
   ping -c 3 192.168.123.161      # Unitree's motor computer: must answer
   ping -c 3 192.168.123.120      # the LiDAR: one of these two should answer
   ping -c 3 192.168.123.20
   ping -c 3 192.168.123.164      # the Jetson
   ```
   Neither LiDAR address answers? The LiDAR announces itself every second; the source address shown is its own:
   ```
   sudo tcpdump -i any -n udp port 56000 -c 3
   ```
4. **Set the LiDAR's address** in `MID360_config.json`: the line `"ip" : "192.168.123.120"`. Change it if the
   LiDAR is `.20` (or anything else). Then, in a robot shell: `cd /workspaces/humanoid/ros2_ws && colcon build
   --packages-select livox_ros_driver2`.
5. **Clocks:** `date` on the laptop, and on the Jetson (`ssh unitree@192.168.123.164 date`, password usually `123`
   or `Unitree0408`). More than a second apart: set the laptop's clock to match. (Otherwise RViz drops data as
   "too old".)

**Pass:** `.161` answers, you know the LiDAR's address, clocks agree.

---

## Part C. Is the robot heard? (5 min)

1. **Start the container with the robot's network settings** (skip if it is already running from Part A):
   ```
   xhost +local:root
   cd ~/humanoid/docker
   ROS_DOMAIN_ID_HUMANOID=0 ROS_DISCOVERY_RANGE=SUBNET docker compose -f compose.linux.yaml up -d
   ```
   (Started earlier without those two settings? `docker compose -f compose.linux.yaml down`, then this again.)
2. **In a robot shell:**
   ```
   echo $ROS_DOMAIN_ID              # 0
   ros2 topic hz /lowstate          # Pass: about 500 Hz. Ctrl+C to stop.
   ```
   Nothing? Wi-Fi really off? Laptop really 192.168.123.222? `robot_env.sh` sourced in this shell? Don't go on
   until this works.

---

## Part D. Perception, no policy running (30 min)

**1. Start our stack.** The walking controller loads but stays in `wait`: it sends nothing.
```
ros2 launch bringup g1.launch.py sim:=false \
  policy_type:=rsl_rl_g1_flat \
  checkpoint:=/workspaces/humanoid/training/models/g1_walk/model_12400.pt
```
- RViz opens.
- **Keep the robot still for 5 s after launching**: the odometry levels itself on the first second of IMU data.
- Expected: the RealSense driver reports it finds no camera (it is plugged into the Jetson). Ignore it.
- Note any other red `ERROR` lines.

**2. Start recording** (Part G) in another robot shell before step 4.

**3. Check each piece** (another robot shell). Each should show roughly these rates:
```
ros2 topic hz /livox/lidar           # ~10 Hz    the LiDAR
ros2 topic hz /livox/imu             # ~200 Hz   the LiDAR's IMU
ros2 topic hz /Odometry              # ~10 Hz    FAST-LIO (where the robot is)
ros2 topic hz /joint_states          # ~50 Hz    the joints, from /lowstate
ros2 topic hz /height_scan           # ~50 Hz    the policy's terrain scan (only with an NVIDIA GPU)
ros2 topic echo --once /height_scan/observed_share   # how much of the scan the map has seen: above 0.5
ros2 run tf2_ros tf2_echo odom pelvis                # the robot's pose: stays put while it is still
ros2 topic echo /walk_controller/state               # "wait"
```

**4. RViz.** Set **Fixed Frame** (top left) to `odom`. You should see: the robot model, the LiDAR scans in the world
(`/cloud_registered`) and FAST-LIO's map (`/Laser_map`), the path, the elevation map and `/height_scan/points` (the
dots the policy sees). Missing a display? Add → By topic.

**5. The joint check** (the most important check of the day). Safety puts the robot in **damping** (soft motors).
Gently move **one joint at a time** by hand: bend the left knee, lift the right arm forward, turn the waist, bend
each ankle.
**Pass:** the robot model in RViz moves the **same joint the same way**. Do 3-4 joints per side.
A joint that moves the wrong way, or the wrong joint moving: **stop here** (the policy would kick). Write down which.

**6. IMU check.** Tilt the robot slightly forward on the gantry.
**Pass:** the model in RViz tilts forward too, and `ros2 topic echo /g1/tilt` rises.

**7. Odometry check.** Move the robot about 1 m on the gantry (or carry it), turn it, bring it back to the start.
**Pass:** the path in RViz follows the motion and ends within a few cm of the start; nothing jumps or drifts while
the robot is still.

**8. Height map check** (with an NVIDIA GPU). Robot standing or held on flat floor.
**Pass:** `/height_scan/points` is a flat sheet around the feet, at the floor, with no bumps where the legs are. Put a
box or board in front of the robot: it shows up as a raised patch in the right place.

**9. Cable check** (before any policy runs). With the controller still in `wait`, unplug the Ethernet for 2 s and
plug it back. **Pass:** `ros2 topic hz /lowstate` comes back to ~500 Hz. (During Part F a lost cable makes the
controller go limp after 0.1 s.)

Stop the recording (Ctrl+C in its shell). Log it.

---

## Part E. Switch the robot to our control (5 min)

Unitree's own walking controller must be **off**, or it and ours both command the motors. Unitree's deployment
guide does it like this; **confirm with Safety**, who knows this robot:
1. Robot hanging in the gantry, in Unitree's zero-torque / damping state.
2. On the Unitree remote: **L2 + R2** → "debug mode" (Unitree's controller stops commanding the motors).
3. Lower until the **feet just touch the floor**, gantry rope slack but attached.

---

## Part F. With the policy (30 min)

**Before every start, have the "limp" command typed in a robot shell, ready to press Enter:**
```
ros2 service call /walk_controller/stop std_srvs/srv/Trigger
```
After a stop the controller stays limp until the launch is restarted (Ctrl+C in its shell, launch again).

### 1. Stand, flat policy
The launch from Part D is running (restart it if you stopped it). Start a recording (Part G). Then:
```
ros2 service call /walk_controller/start std_srvs/srv/Trigger
```
- It eases into the standing pose over 2 s, then the policy holds it.
- Watch for 20-30 s. **Pass:** a calm stand: no shaking, no buzzing, no sudden kick.
- Then the limp command. **The robot goes limp: Gantry catches it.**
- Anything odd: limp command, write it down, keep the bag, think before trying again.

### 2. A few steps with the PS4 controller (only if step 1 passed cleanly)
1. Restart the launch, start a recording, start the controller (as in step 1), let it stand.
2. Plug the PS4 controller into the laptop. In a robot shell:
   ```
   ros2 launch teleop console.launch.py
   ```
   That starts the controller's driver, the teleop and the operator console window. Or, without the window:
   `ros2 run joy game_controller_node` in one robot shell and `ros2 run teleop gamepad_teleop` in another.
3. Controls:
   - **OPTIONS**: unlock (with the sticks let go). It starts locked.
   - **Left stick**: walk forward/back, step sideways. **Right stick**: turn.
   - **Letting go** of the sticks stops the robot. **CIRCLE**: stop and lock.
   - Full stick is 1.0 m/s: use **tiny stick movements**.
4. A small push forward: a few steps, let go. Then small turns. Gantry follows the robot.
   **Pass:** it walks where it's told and stops when you let go.
5. No controller? `ros2 run teleop keyboard_teleop` in a robot shell: `w`/`s` forward/back, `a`/`d` sideways,
   `q`/`e` turn (each press adds one step of speed), `space` stops.

### 3. The height-map policy (only with an NVIDIA GPU and a good height map in Part D-8)
Ctrl+C the launch, then:
```
ros2 launch bringup g1.launch.py sim:=false \
  policy_type:=rsl_rl_g1_heightmap \
  checkpoint:=/workspaces/humanoid/training/models/g1_open_heightmap/model_10992.pt
```
It waits for `/height_scan` before standing. Then the same as steps 1-2: stand, then a few steps on flat floor. On
flat ground it should behave like the flat policy; if it's worse, suspect the height scan.

### 4. Optional, last: the navigator to a clicked point
Only if everything above was clean. In a robot shell:
```
ros2 run navigation navigator --ros-args -p map_frame:=odom -p speed_feedback:=false -p max_speed:=0.3
```
In RViz, "2D Goal Pose" (toolbar), click a point 1 m in front of the robot. It walks there and stops. Touching a
stick on the PS4 takes over and stops the navigator.

---

## Part G. Record everything (rosbags)

A rosbag records the topics to a file, so afterwards we can replay the run in RViz and the sim and debug it.
**Record every run** from Part D on. In its own robot shell, named after the run:
```
mkdir -p /workspaces/humanoid/bags && cd /workspaces/humanoid/bags
ros2 bag record -o $(date +%H%M)_stand_flat \
  /lowstate /lowcmd /joint_states /tf /tf_static /robot_description \
  /livox/lidar /livox/imu /Odometry /path /cloud_self_filtered \
  /elevation_mapping_node/elevation_map_raw /height_scan /height_scan/points /height_scan/observed_share \
  /height_scan/feet_share /cmd_vel /cmd_vel/teleop /cmd_vel/nav /walk_controller/state /g1/tilt /g1/velocity
```
- Change `stand_flat` to describe the run (`perception`, `walk_flat`, `stand_heightmap`, ...).
- **Ctrl+C** stops it.
- About **0.5 GB per minute** (mostly the LiDAR). Check free space now and then: `df -h ~`.
- The bags end up in `~/humanoid/bags` on the laptop.
- **Film every run** with a phone; say the bag's name at the start of the video.

---

## Part H. The log (one line per run)

| Time | Part/step | Policy | What we did | What happened | Bag name |
|---|---|---|---|---|---|
| | | | | | |

Write down every surprise, error message and number (Hz values, how far the odometry drifted), even if it seems
minor.

---

## Part I. Pack up
1. Limp command, robot in damping (Safety), then Unitree's normal shutdown.
2. Stop the recordings (Ctrl+C) and the launch.
3. `docker compose -f compose.linux.yaml down` (in `~/humanoid/docker`).
4. Back up the bags (`~/humanoid/bags`) and the log.

---

## Part J. When something doesn't work

| Symptom | Likely cause | Try |
|---|---|---|
| `ping` fails | laptop address or cable | Part B-2; `ip -br addr`; another port on the robot |
| Container won't start: "could not select device driver" | no NVIDIA runtime | install the NVIDIA Container Toolkit, or delete `gpus: all` in `compose.linux.yaml` (no elevation map) |
| RViz doesn't open: "could not connect to display" | windows not allowed | `xhost +local:root` on the laptop, then launch again |
| `/lowstate` silent | Wi-Fi on, wrong address, shell without `robot_env.sh`, container started without the two settings | Part B-1/2, Part C |
| `/livox/lidar` silent | LiDAR still sending to the Jetson, wrong LiDAR address, or Unitree's software holding the LiDAR | Part A-5, Part B-4; on the Jetson: `ssh unitree@192.168.123.164` then `sudo ss -ulnp \| grep 56` |
| No `/Odometry` | no LiDAR, or FAST-LIO crashed | its lines in the launch output |
| No `/height_scan` | no NVIDIA GPU / CuPy | flat policy only |
| RViz: "message too old" / "extrapolation" | laptop clock far off the robot's | Part B-5 |
| `/walk_controller/start` says "no /lowstate yet" | the robot isn't heard | Part C first |
| PS4 does nothing | locked, or no driver | press OPTIONS with the sticks let go; `ros2 topic echo /joy` should change when you press buttons |
| Robot shakes or kicks | gains, joint order, IMU | **limp command**; redo the joint check (D-5); keep the bag |
| Robot goes limp by itself | `/lowstate` gap > 0.1 s (cable, busy laptop) or it tipped over | the controller's log line says which; secure the cable; close other programs |
