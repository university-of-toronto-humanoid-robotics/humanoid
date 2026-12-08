# ros2_ws: the G1's software

How the packages fit together, and how to test all of it without the robot. For the real robot see
[docs/robot.md](../../docs/robot.md).

## The rule: the sim replaces the hardware, and nothing else

The real G1 gives us `/lowstate` (joints, IMU), `/livox/lidar` and `/livox/imu` (the Mid-360 on its head) and the
head camera, and takes `/lowcmd` (motor targets). `mujoco_g1_walk_sim` publishes and obeys exactly these, so every
other node is the one that runs on the robot. `ros2 launch bringup g1.launch.py` starts it all; `sim:=false` swaps the
sim for the real drivers.

```
 hardware (sim or the G1)          software, the same either way
  /lowstate ───────────────▶ joint_state_bridge ─▶ /joint_states ─▶ robot_state_publisher ─▶ TF
  /livox/lidar, /livox/imu ▶ gravity_align → FAST-LIO → self_filter → elevation map → height_scan ─┐ /height_scan
  /lowstate ───────────────▶ walk_controller ◀──────────────────────────────────────────────────────┘
  /lowcmd   ◀─────────────── walk_controller ◀── /cmd_vel ◀── cmd_vel_mux ◀── teleop / navigator / the sim's script
```

- **`walk_controller`** (`policy/`) runs the trained policy 50 times a second. It sends nothing until
  `/walk_controller/start`; then it eases into the standing pose and hands over to the policy. `stop`, a fall (tilt past 29°), flailing (a waist or
  arm joint over 15 rad/s) or a 0.1 s gap in `/lowstate` makes it go limp; joint targets are kept within 0.5 rad of
  each joint's range. `/walk_controller/state`: `wait`, `stand`, `walk`, `damp`.
- **The sim also plays the gantry and the operator:** the robot hangs until the controller walks, then the
  scenario's motion script (or a person, or the navigator) drives it.
- **The head camera** is rendered by the sim as the RealSense driver would publish it. Its depth cloud only goes into
  the elevation map with `depth_in_map:=true` (worse in the sim: the policy fell far more often).
- **For testing only,** the sim publishes `/clock`, `/ground_truth/odom` and `/ground_truth/height_scan`, and ends
  with a report of FAST-LIO's error against the true pose and `/height_scan`'s against the true terrain.

## Running a test

Build once with `colcon build --symlink-install` from `ros2_ws/` (the sims find scenes and checkpoints through the
symlinks). The elevation map needs an NVIDIA GPU; everything else runs anywhere.

```bash
ros2 launch bringup g1.launch.py                                   # scenario room_walk: flat policy, a loop in a room
ros2 launch bringup g1.launch.py scenario:=course_full             # the whole Mobility Trial with the navigator
ros2 launch bringup g1.launch.py scenario:=course_stairs           # just the stairs
ros2 launch bringup g1.launch.py scenario:=room_stairs_heightmap scan:=true_terrain   # perfect heights, to tell policy from map
```
- `policy_type:=` / `checkpoint:=` override the scenario's policy; `viewer:=false rviz:=false` run without windows;
  `foxglove:=true` adds foxglove_bridge. All arguments: `ros2 launch bringup g1.launch.py --show-args`.
- The run ends with the scenario, printing e.g. `FAST-LIO vs ground truth over 51.7 m ...: translation RMSE 0.029 m`
  and, with a navigator route, `Route end vs the true pelvis: 17 cm off`.
- **Perception alone, no physics:** `ros2 launch bringup perception.launch.py use_sim_time:=true`, then
  `ros2 run bridge mujoco_mid360_sim` (a scripted path, exact control of the motion).

## Scenarios

A YAML file in `sim/scenarios/`, chosen with `scenario:=<name>`. Paths are relative to the repo root.

```yaml
scene: sim/g1_course_scene.xml                     # includes description/g1/g1_29dof_mjlab.xml
spawn: {x: 11.0, y: 4.21, yaw: 3.141592653589793}  # pelvis position (m) and heading (rad)
duration: 360.0                                    # s of sim time, at most
policy:
  type: rsl_rl_g1_heightmap                        # policy/policy/walk_policy.py
  checkpoint: training/models/g1_open_heightmap/model_10992.pt
motion:
  type: navigator                                  # bridge/bridge/motion.py
  route: full_course                               # navigation/routes/full_course.yaml
```

| Scenario | What |
|---|---|
| `room_walk` (default) | Flat policy, a 52 m loop in a walled room with boxes and steps |
| `room_stairs_heightmap` | Height-map policy up the room's 20 cm steps and back |
| `ci_walk` | 2 m on flat ground; CI runs it on every pull request, without a GPU (`tools/ci_sim_test.sh`) |
| `course_full` | The Mobility Trial out and back with the navigator (`routes/full_course.yaml`) |
| `course_stairs` | The course's stairs only, with the navigator |
| `course_ramps`, `course_ramps_heightmap` | The course's 15° ramps, scripted, height-map policy |
| `course_start_navigate` | The navigator on a loop in the start area |
| `course_start_localize` | The localizer finding the robot on the course map |
| `room_teleop`, `course_teleop`, `course_teleop_heightmap` | No script: drive it yourself with `teleop` (a fall respawns) |

Motion types (`bridge/bridge/motion.py`): `waypoints` (points, speed), `velocity` (timed segments), `operator` (a
person with `teleop`), `navigator` (our navigator walks a route on the localizer's pose). Policy types
(`policy/policy/walk_policy.py`): `rsl_rl_g1_flat` (98 inputs, blind) and `rsl_rl_g1_heightmap` (+ the 693-point
`/height_scan`). A new type is a class registered in the `*_TYPES` dict at the bottom of either file. A new scene must
include `description/g1/g1_29dof_mjlab.xml` and keep its own geoms in geom group 0 (spawn height and the fall check
use it).

## Where things are

| Package | What |
|---|---|
| `bringup/` | `g1.launch.py` (everything), `perception.launch.py`, configs, RViz layout |
| `bridge/` | The sims (`mujoco_g1_walk_sim.py`, `mujoco_mid360_sim.py`, `g1_model.py`, `scenario.py`, `motion.py`, `head_camera.py`), `joint_state_bridge.py`, and perception helpers: `gravity_align.py`, `body_to_pelvis.py`, `self_filter.py`, `depth_self_filter.py` |
| `policy/` | `walk_controller.py` (states, safety, `/lowcmd`), `walk_policy.py` (policy types), `g1.py` (joint order, standing pose, gains), `lowcmd.py` (the checksum the robot wants) |
| `perception/` | Vendored `fast_lio`, `livox_ros_driver2`, `elevation_mapping_cupy`; ours: `height_scan` (map → the policy's scan) and `localization` (where the robot is on the course map) |
| `navigation/` | The navigator (routes in `routes/`), `cmd_vel_mux` |
| `teleop/` | Keyboard and PS4 driving, the operator console |
| `interfaces/unitree_hg/` | Unitree's `LowState` / `LowCmd` messages |

Settings: `perception/fast_lio/config/mid360.yaml` (FAST-LIO), `bringup/config/g1_elevation_mapping.yaml` (the map).
