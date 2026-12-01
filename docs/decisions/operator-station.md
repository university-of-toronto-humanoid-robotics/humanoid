# The operator station: operator, laptop, robot

How the operator, the operator's laptop and the G1 connect for the Mobility Trial, and what happens when the
connection between them fails. The console itself: `ros2_ws/src/teleop/README.md`.

Givens: we enter mobility only; the organizers provide the G1; we don't yet know if we'll get a tether or Wi-Fi.

## Who and what is where

```
 ROBOT (G1)                                           OPERATOR STATION (table + chair, can't see the robot)
 ───────────────────────────────────────────          ─────────────────────────────────────────────────
 Unitree low level, Mid-360, RealSense drivers         operator_console     one window: everything the
 walk_controller  (50 Hz control: always here)                              operator knows
 FAST-LIO, elevation map, localizer, navigator         gamepad_teleop       the controller, headless
 cmd_vel_mux, robot_status, camera compression         game_controller_node
        │                                                       │
        └──────────── Ethernet tether, or Wi-Fi ────────────────┘

 E-STOP PERSON: holds the robot's e-stop at all times (rules). Not the operator.
 CABLE HANDLER: at the lane entrance, if tethered (rules: one, no sticks).
```

**The rule behind the split:** everything that keeps the robot safe runs on the robot. A bad link may cost the
operator their view; it never leaves the robot doing something it shouldn't. The laptop only sends wishes
(`/cmd_vel/teleop`, button presses) and shows what comes back.

## The ROS interface between laptop and robot

The laptop runs no robot node. Everything crosses as these topics and services:

| Direction | Name | Type | Notes |
|---|---|---|---|
| → robot | `/cmd_vel/teleop` | `geometry_msgs/Twist`, 20 Hz | The sticks. `cmd_vel_mux` gives it priority over the navigator |
| → robot | `/g1/autonomy_mode` | `std_msgs/String`, latched | The declared level: `teleop`, `supervised` or `full` |
| → robot | `/operator/heartbeat` | `std_msgs/Header`, 5 Hz | The console is alive (see below) |
| → robot | `/navigator/start`, `/navigator/stop` | `std_srvs/Trigger` | Supervised driving |
| → robot | `/goal_pose` | `geometry_msgs/PoseStamped` | "Walk there" (console v2: click on the minimap) |
| → robot | `/walk_controller/use_walk`, `use_recover`, `auto_recover` | Trigger / SetBool | Policy switching: [policy-manager.md](policy-manager.md) |
| ← robot | `/g1/head_camera/color/image_raw/compressed` | `sensor_msgs/CompressedImage` | The only video that crosses the link |
| ← robot | `/g1/velocity`, `/g1/tilt` | TwistStamped, Float32 | `robot_status`: what the robot actually does |
| ← robot | `/walk_controller/state`, `/navigator/state` | `std_msgs/String`, latched | |
| ← robot | `/localizer/pose`, `/navigator/path` | PoseStamped, Path | Console v2: the minimap |

Nothing else needs to cross. RViz, the elevation map's full grid and the raw camera stay on the robot.

## When the connection fails

| What fails | What the robot does | What the operator sees |
|---|---|---|
| Laptop → robot (commands stop) | `walk_controller` stops 0.5 s after the last `/cmd_vel`, and stands. A route the navigator is following goes on: it runs onboard | Usually also the next row |
| Robot → laptop (status stops) | Nothing changes | `ROBOT LINK LOST` after 1 s |
| Video only | Nothing changes | `CAMERA STALE` after 0.5 s: a frozen image never looks live |
| The console crashes or closes | Teleop: stops, as above. Navigator: goes on (but see the heartbeat) | |
| The controller is unplugged | `gamepad_teleop` sends zeros, locks, and stays locked when it's back | `NO CONTROLLER` |

**The heartbeat.** The console publishes `/operator/heartbeat` 5 times a second. Proposed for `cmd_vel_mux` or
the navigator (not done yet): in `supervised` mode, if the heartbeat stops for 2 s, pause the navigator, because
nobody can see what it's doing. In `full` mode, carry on: full autonomy means no operator.

**Detecting staleness without synced clocks.** The console judges freshness by when a message *arrives* on the
laptop, not by its timestamp, so it works even if the laptop's and the robot's clocks differ. Sync them anyway
(chrony, the laptop following the robot), so that logs from both line up.

## Making the link work

- **Tether if we can.** The rules allow one, and the venue's Wi-Fi may be crowded. Static IPs on a direct cable.
- **Discovery.** ROS 2 finds the other machine with multicast, which Wi-Fi access points often block. Use Cyclone
  DDS (already in the image, `rmw_cyclonedds_cpp`) with each machine listing the other's IP as a peer, on both
  ends, with the same `ROS_DOMAIN_ID`. The Linux container is private to one PC by default; override it as in
  the teleop README.
- **Video QoS.** The console subscribes to the camera best-effort with a queue of 1: on a weak link it drops old
  frames instead of falling behind.
- **Bandwidth.** About 0.5 MB/s of video in the sim and 1.7 MB/s from a real RealSense at 640×480, 15 fps; status
  is a few kB/s. If Wi-Fi struggles, lower the camera's resolution or frame rate on the robot, or the JPEG
  quality (`.../compressed/jpeg_quality`).
- **Test it before the event:** the real robot, the real laptop, a crowded Wi-Fi network, and the robot walking
  out of range.

## Setting up on the day

The robot is the organizers', so everything must install quickly on an unfamiliar G1:

1. **Ask the organizers early:** can we run our own software on the G1's computer (an ARM Jetson: our image is
   x86 today), or connect our own computer to it, and can we have a tether?
2. **Robot side:** one launch, `ros2 launch bringup g1.launch.py sim:=false ...`, ideally started at boot.
3. **Laptop:** `docker compose -f docker/compose.linux.yaml up -d`, then `ros2 launch teleop console.launch.py`.
4. **Before each trial,** from the console: robot link, camera, controller, localizer and navigator lights green;
   the declared autonomy level set; the trial timer at zero. The e-stop person ready.

## Prep day: mapping

The rules allow pre-mapping of the course on the preparation day. Rodean is working on the localizer's side
(recording a map with the real robot and loading it). The console will get a mapping mode for it: start,
drive the course, save, load for the trials.
