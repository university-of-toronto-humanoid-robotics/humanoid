# Train and run the G1

The original height-map policy and the new competition tasks are both available.
For native Apple Silicon setup, see [the Mac guide](../docs/native-macos.md).
For the existing rough height-map checkpoint on a fixed Mobility Trial route,
see [evaluation/README.md](evaluation/README.md).

Two Colab notebooks serve different policy families:

- [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) trains or continues
  `G1-Flat-HeightMap`, `G1-Rough-HeightMap`, `G1-Open-HeightMap`, and
  `G1-Open-Maze-HeightMap`, with a
  choice of bundled or Drive checkpoints and W&B logging.
- [colab/train_g1.ipynb](colab/train_g1.ipynb) trains the new `Flat`, `Open`,
  `Competition`, and related tasks. Keep checkpoints within the same task family.
- [colab/train_blind_recover.ipynb](colab/train_blind_recover.ipynb) fine-tunes the
  blind flat walker (`models/g1_walk/model_12400.pt`) with robots split across
  flat, ramps, and obstacles.

### Fine-tune the existing rough height-map checkpoint on Open terrain

`G1-Open-HeightMap` uses the same Open lanes, flat-patch spawning, lane velocity
commands, and terrain progression as `Open`. Its policy and rewards come from
`G1-Rough-HeightMap`: 791 actor inputs, 806 critic inputs, a pelvis-relative
33 × 21 height scan, and 29 joint actions. It has no crouch command or arm
override. It adds an `arm_pose` penalty (weight −0.5) for squared shoulder and
elbow displacement from the default pose; the other height-map tasks keep their
original rewards. It also adds a beam-specific clearance penalty (weight −2):
when a moving foot is over a step-over beam, it is penalized for being less than
12 cm above the beam; foot contact in that beam patch adds a further penalty.
The existing terrain clearance reward remains in place. Beam-only foot rays
identify step-over beams, while the normal height scan still sees them. This
does not change the 791 actor inputs, 806 critic inputs, or 29 actions, so
existing Open height-map checkpoints remain compatible. The original `Open`
task still uses its separate 793-input policy.

In [the height-map Colab notebook](notebooks/train_colab.ipynb) or its
[Drive-source version](notebooks/train_colab_drive.ipynb), select
`G1-Open-HeightMap` and keep **Start from checkpoint** checked. Choose
**Repository model** and `training/models/best_g1_rough_heightmap/model_5996.pt`
for the first transfer. For another fine-tuning run, choose
`training/models/g1_open_heightmap/model_6995.pt`; the notebooks select it by
default when it is present in the source archive. Start with a small GPU run to
measure memory before increasing `NUM_ENVS`; Open's walls and the older task's
contact allocation can use substantially more memory than flat terrain. The
new run saves under `MyDrive/humanoid/logs/rsl_rl/g1_open_heightmap/` and can
later resume from a selected Drive checkpoint.

To watch the starting policy on your Mac, activate `.venv-mjlab`, change to
`training/`, and run:

```bash
mjpython scripts/play.py G1-Open-HeightMap --viewer native --device cpu --num-envs 1 \
  --checkpoint-file models/best_g1_rough_heightmap/model_5996.pt
```

To inspect a specific Open terrain difficulty, add `--terrain-level 0` through
`--terrain-level 9`. Fixed-level playback generates one full-length lane with
10 tiles at that training row's difficulty and spawns the robot on a flat patch
near its beginning. In Viser, **Reset Environment** respawns the robot on the
current lane. The separate **Terrain → New Lane Seed** button restarts the
simulator with a new lane; the browser reconnects after the terrain and
checkpoint load.
The original random facing and two-way lane commands are used in playback and
training. `G1-Open-HeightMap` resets the robot if its root leaves the lane grid
or crosses the outer corridor boundary.
The player prints the lane seed; set
`G1_PLAY_TERRAIN_SEED` to reuse that exact terrain.
Without the flag, playback uses a 4 × 5 random terrain sample whose rows are
not curriculum levels. Fixed-level playback starts with the camera 3 m from
the robot.

After fine-tuning, [the course route evaluator](evaluation/README.md) can
load the new checkpoint with `--checkpoint` because it uses the same policy
layout. The route evaluator's default checkpoint remains `model_5996.pt`.

### Winding Open lanes with wall clearance

`G1-Open-Maze-HeightMap` is a separate task for practicing narrow turns. Each
8 m tile has a narrow opening with a collidable door leaf swung into the approach,
then a deeper, offset opening between plain walls. The tile also has low sills,
a short ramp, and step-over beams; there are no stairs or overhead bars.
The door approach skirts its leaf; the plain-wall approach stays centered on
the second opening instead of hugging the side wall.
Rows 0–9 narrow both openings from about 1.4 m to 0.93 m and raise the ramp and beams.
The training grid retains 10 rows × 11 columns and the distance-based terrain
curriculum. An ordered series of position targets takes the robot around the open
leaf, through the doorway, and through the wall passage. The command generator
turns those targets into the same body-frame velocity command seen by the policy;
it advances when a target is reached or passed. Robot spawn yaw remains random.
It uses tighter target tolerances at the openings. Each episode samples a passage
speed from 0.20–0.25 m/s and an open-section speed from 0.40–0.45 m/s. The sampled
speeds and route stay fixed for the episode, even when the command manager
resamples. Like the competition evaluation follower, the maze controller
projects the robot onto its route, aims at a point 0.30 m ahead near passages
or 0.50 m ahead elsewhere, and produces forward, sideways, and yaw commands.
It filters measured forward speed over 0.30 s and applies proportional feedback
with gain 0.8; the resulting forward command is capped at 0.30 m/s near passages
and 0.60 m/s elsewhere. It turns in place when the heading error exceeds 0.65 rad.
The look-ahead target stops at each waypoint so it cannot skip the door approach.
The wall and door-leaf clearance check can substitute a visible waypoint or a
short lateral alignment move; if none is clear, it commands zero. The first
step-over beam sits after the doorway.
This task directs every robot along the route rather than sampling stand-still commands.
The wall reward penalizes pelvis, hip, knee, elbow, or wrist points that come
within 12 cm of a wall or door leaf after a 12 cm body allowance. The
penalty is zero beyond that margin. It also retains Open's general foot-clearance,
beam-clearance and arm-pose rewards.

`G1-Open-HeightMap-v2` and `G1-Open-Maze-HeightMap-v2` are the Open lanes and
the maze with the same reward changes (same inputs and actions, so checkpoints
load in all four; runs save under `logs/rsl_rl/g1_open_heightmap_v2/` and
`logs/rsl_rl/g1_open_maze_heightmap_v2/`). Only the Open lanes have stairs,
the course's ramp layouts, and diagonal and V beams; the maze has none of them.

- Look-ahead: ray patches in front of each sole (from the toe to 0.42 m ahead)
  raise that foot's clearance target from 10 cm to 8 cm above what is coming.
  A beam-only patch looks for beams. A ground patch looks for the first step
  up (more than 5 cm between neighbouring rays, so ramps never count): a
  20.3 cm riser asks for a 28 cm swing, one riser at a time.
- While either foot has a beam under or ahead of it, the gait reward pays its
  full value instead of holding the feet to the 0.6 s clock. Stepping over a
  9 cm beam with a 20 cm foot takes a step of about 0.3 m, longer than the
  clock allows at lane speeds.
- Hip yaw and roll, and the wrists (added to `arm_pose`), are penalized for
  moving away from the default pose (weight −0.5, squared). Maze policies drift
  to about 1 rad toes-out with splayed hips and bent wrists, which catch on
  doorways. Unitree's posture reward no longer notices: it is
  `exp(−mean error)` over all 29 joints, and the loose wrists alone keep it near 0.
- Torso tilt (`body_orientation_l2`) weight −1 → −5; at −1 it was too small
  next to velocity tracking to change anything.
- Beam clearance is measured at the lowest point of the sole's collision
  capsules (toe or heel), not the mid-foot site, which a pitched foot hid by
  about 3.5 cm: the look-ahead and `beam_clearance` ask for that point to be
  8 cm above the beam top, and the step look-ahead 8 cm above the next tread. In `beam_clearance` the foot-contact cost was 98% of
  the term, so the lift part (shortfall × foot speed) is also its own term,
  `beam_lift` (weight −40): about −0.4/s on course-height beam lanes, a tenth of
  the tracking reward there, and 0 once the feet clear.
- `foot_on_edge` (from the G1-Comp tasks, weight −0.2 there) is off (weight 0).
  At −1 policies stopped at the foot of the stairs: on 24 cm treads the 20 cm
  sole patch only misses both edges within about ±2 cm of the tread centre, so
  even good climbers paid it ~15% of the time on stairs, and standing on flat
  ground was the cheapest way out.
- Velocity tracking counts only forward and sideways speed. Unitree's version
  also penalizes vertical speed, so on course stairs at 0.4 m/s climbing
  scored 0.41 and standing at the bottom 0.53, and fine-tuned policies learned
  to mark time in front of the first riser. It is also narrower (std 0.5 → 0.35
  m/s): standing still when told to walk at 0.4 m/s pays 27% instead of 53%,
  while walking 0.1 m/s too slowly still pays 92%.
- `G1-Open-HeightMap-v2` has 5 of its 11 lane columns all stairs (Open: 3),
  4 mixed (Open: 6) and 2 all ramps, for more practice at course-height risers.
- In `G1-Open-HeightMap-v2`, half the commands that turn a lane robot more than
  37° make it turn on the spot first and walk once it faces the new heading
  (yaw rate 2 × heading error, up to 1 rad/s), as the course route follower does:
  about 6% of the time, including on stair landings. Before, robots always
  walked while turning, and on the course's top landing (E) policies slid
  backwards into the wall while turning on the spot.

The look-ahead patches feed rewards only; the policy still sees beams and
steps in its height scan.

### Noisy elevation map (v3)

`G1-Open-Noisy-HeightMap-v3`, `G1-Open-Maze-Noisy-HeightMap-v3` and
`G1-Mixed-Noisy-HeightMap-v3` are the v2 tasks with the actor's 693-value scan
taken from a simulated elevation map instead of the true terrain with ±2 cm noise
([student_mapping/observation.py](g1_comp/student_mapping/observation.py), from `kartik/rpl`,
whose `student_mapping/README.md` has its calibration against a ROS capture).
It covers what the head LiDAR can see, remembers it, updates at 3 Hz,
fills unseen cells from the feet or by inpainting, and adds height and pose
noise: about 7 cm mean error against the true scan, close to the ROS map.
It is a single scan, not a history, so the inputs stay 791/806 and the
checkpoints run on `walk_controller` unchanged. The critic keeps the true scan.

Rewards are v2's with two changes: `hip_pose` −0.5 → −0.1, since
`model_10992`'s wide hips (0.4–0.7 rad roll and yaw on stairs) are what
let it go down stairs, and `wall_contact` (−3, from `kartik/rpl`) for any
robot-to-wall contact. Wall geoms are now in a `lane_walls` body for its sensor.

`G1-Mixed-Noisy-HeightMap-v3` puts Open-v2's lanes and the maze in one world
(15 columns: 4 mixed, 5 stairs, 2 ramps, 4 maze), so stairs and doors are
trained together rather than one after the other. Robots on the maze columns
follow the maze route and get its `wall_proximity` penalty; the others get
Open-v2's lane commands. Its playback is the Open task; watch doors with
`G1-Open-Maze-Noisy-HeightMap-v3`. From `training/`:

```bash
python scripts/train.py G1-Mixed-Noisy-HeightMap-v3 \
  --from models/g1_open_heightmap/model_10992.pt --env.scene.num-envs 2040
```

Use a multiple of 15 robots, so every column gets the same number. The map adds
a 51 × 51 ray probe and a 100 × 100 map per robot, so measure GPU memory with a
small run before raising the count.

The policy layout is the same as `G1-Open-HeightMap` (791 actor inputs, 806 critic
inputs, 29 actions), so its checkpoints can be loaded directly for inspection or
fine-tuning. In either Colab notebook, select `G1-Open-Maze-HeightMap` as the task;
its runs save under `logs/rsl_rl/g1_open_maze_heightmap/` in the chosen output
directory. Fixed-level playback starts immediately before the first doorway.
The maze has its own difficulty and geometry, so inspect it before
training; the Open checkpoint has not yet learned these turns.

On your Mac, from `training/`, inspect the narrowest level (9) with your current checkpoint:

```bash
python scripts/play.py G1-Open-Maze-HeightMap --terrain-level 9 \
  --viewer viser --device cpu --num-envs 1 \
  --checkpoint-file models/g1_open_heightmap/new_rwd/model_7994.pt
```

Open <http://localhost:8080>. **Reset Environment** repeats the lane, and
**Terrain → New Lane Seed** changes the random spawn patch. To see the layout without a
policy, use `--agent zero` in place of `--checkpoint-file ...`.
Viser shows the full route in teal, numbered waypoints for the current tile,
and the active target in yellow. A blue target is a short lateral alignment move
around the open door leaf. A red target means the path is blocked and the command
is zero. If the robot is already inside the route checker's clearance margin,
it may still move along a path that increases clearance. The **Maze route** panel
reports the target and the actual velocity command.
Manual twist sliders are disabled for this fixed-route task.

To begin fine-tuning on a chosen curriculum row, set `START_TERRAIN_LEVEL` to
`0`–`9` in either Colab notebook. `-1` keeps the usual random start on rows 0–1.
This selects the row only when the training environment starts; the curriculum
can still promote or demote robots on later episode resets. From a terminal,
the equivalent option is:

```bash
python scripts/train.py G1-Open-Maze-HeightMap --start-terrain-level 6 \
  --from models/<checkpoint>.pt
```

## Quick start (copy, paste)

**1. Turn on the container.** Docker Desktop must be running. In your `humanoid` folder:

```bash
docker compose -f docker/compose.windows.yaml up -d --build
docker compose -f docker/compose.windows.yaml exec dev bash
```

Then, inside the container:

```bash
source /opt/mjlab/bin/activate && cd training
```

**2. Look at a world** (no model: the robot just stands, then falls). Then open <http://localhost:8080>; `Ctrl+C` to quit. Any task name from [Tasks](#tasks) works:

```bash
python scripts/play.py Stairs --agent zero --viewer viser
```

**3. Train the base model: walking on flat ground** (runs in the background; about 7 s per iteration on a laptop, so 3,000 iterations take about 6 h):

```bash
setsid nohup python scripts/train.py Flat --env.scene.num-envs 4096 --agent.max-iterations 3000 --agent.logger tensorboard --agent.run-name base > logs/flat_base.log 2>&1 &
```

**4. See how far training got:**

```bash
grep -o "Learning iteration *[0-9]*/[0-9]*" logs/flat_base.log | tail -1
```

**5. Stop training:**

```bash
pkill -f "[t]rain.py"
```

**6. Fine-tune the base model on another task** (`Open` = everything on the course; or `Ramp`, `Stairs`, ...). The run name and log file are yours to choose:

```bash
setsid nohup python scripts/train.py Open --from logs/rsl_rl/flat/<folder>/model_<N>.pt --env.scene.num-envs 1024 --agent.max-iterations 5000 --agent.logger tensorboard --agent.run-name open1 > logs/open1.log 2>&1 &
```

**7. Watch a trained model** on any task:

```bash
python scripts/play.py Open --viewer viser --checkpoint-file logs/rsl_rl/open/<folder>/model_<N>.pt
```

The same `--from` line continues any run after it was stopped (use the newest `model_<N>.pt`, and lower `--agent.max-iterations` to the number left). On a laptop (8 GB GPU), don't go above 4096 robots on `Flat` or 1024 on the other tasks: past that the GPU runs out of memory and training gets about 10× slower instead of crashing.

First time on this computer? Run this once, in your `humanoid` folder, before step 1:

```bash
git submodule update --init
```

---

## Change the commands

| To... | Change this |
|---|---|
| Use a different world | the task name: `Flat`, `Ramp`, `Stairs`, `Open`, `Rough`, `VeryRough`, `Competition`, or any with `-Crouch` added (see [Tasks](#tasks)) |
| Watch a different saved model | `--checkpoint-file <path to model_<N>.pt>` |
| Watch a world with no model | replace `--checkpoint-file ...` with `--agent zero` |
| See what the robot sees | add `--fpv` (see [First-person view](#first-person-view-and-ros)) |
| Train more or fewer robots at once | `--env.scene.num-envs`: laptop max 4096 on `Flat`, 1024 on the others |
| Train for longer | `--agent.max-iterations 5000` |
| Name the run | `--agent.run-name base`; also change `logs/flat_base.log` to match |
| Let robots start on harder rows | add `--env.scene.terrain.max-init-terrain-level 5` (default 1: they earn the harder rows) |
| Continue from a compatible model | `--from <path to model_<N>.pt>`; the task can differ within one policy family |
| Train without mirror augmentation, to compare | put `G1_MIRROR=0` in front of `setsid` |
| Train with Unitree's full contacts, to compare | put `G1_FULL_CONTACT=1` in front of `setsid` |
| Train in the foreground (watch the output, `Ctrl+C` to stop) | drop `setsid nohup` and everything from `>` onward |
| Save pictures of a world | `python scripts/view_world.py Stairs` → `logs/worlds/` |
| Save a video of a model | `python scripts/record_video.py Open --checkpoint <model_<N>.pt>` → `logs/videos/` |

**Viewer controls** (<http://localhost:8080>):
- **Walk:** Commands → Twist → Enable, then move the sliders.
- **Crouch** (models trained on a `-Crouch` task): Twist → Enable with all sliders at 0, then Base_height → Enable and move the height slider. The robot only crouches when standing still.
- **Respawn:** Reset Environment.

### First-person view and ROS

In the competition the operator may not look at the robot, only at what it sees. To practise that, and to test perception later, the simulated G1 has a camera where its RealSense D435i is (in the head, pitched 47.6° down, as in Unitree's URDF).

**In the viewer.** Add `--fpv` to any play command; the image (color and depth) is under *Camera Feeds* in the viewer's side panel:

```bash
python scripts/play.py Open --fpv --viewer viser --checkpoint-file logs/rsl_rl/open/<folder>/model_<N>.pt
```

**On ROS 2.** Add `--ros` instead. The robot then also follows `/cmd_vel`, like the real one will:

```bash
python scripts/play.py Open --ros --viewer viser --num-envs 1 --checkpoint-file logs/rsl_rl/open/<folder>/model_<N>.pt
```

In two more terminals (each: `docker compose -f docker/compose.windows.yaml exec dev bash`):

```bash
ros2 run rqt_image_view rqt_image_view /g1/head_camera/image_raw
```

```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard
```

| Topic | Type | What |
|---|---|---|
| `/g1/head_camera/image_raw` | `sensor_msgs/Image`, `rgb8`, 640×360, up to 30 Hz | The head camera |
| `/g1/head_camera/depth/image_raw` | `sensor_msgs/Image`, `32FC1` | Its depth, in meters |
| `/g1/head_camera/camera_info` | `sensor_msgs/CameraInfo` | Intrinsics (42° vertical field of view) |
| `/cmd_vel` | `geometry_msgs/Twist` | Forward and sideways speed (m/s) and turning rate (rad/s). The robot stops 0.5 s after the last message |

The real camera looks steeply down, so you see the floor from about 0.5 to 2.5 m ahead and never the horizon. To try another angle: `G1_FPV_PITCH=20` in front of the command (degrees below level). Works on the new tasks only.

---

## Details

### Tasks

A task is the world the robot is put in: the terrain, the commands it gets, and the rewards while training. The same tasks are used for watching and for training.

**The tasks to use** (defined in `g1_comp/tasks.py`, worlds in `g1_comp/worlds.py`). A model from any of them runs, and continues training, on any other.

| Task | World | Use it for |
|---|---|---|
| `Flat` | Flat ground. The robot still gets its height map (it reads flat) | **The base model.** Learns to walk, turn, stop and follow commands. Train this first; everything else starts from it with `--from` |
| `Ramp` | Walled lanes filled with the course's ramp tiles (0.61 m squares): as a "hill" (up, down, up, down) or each tile facing its own way. From 4° on the easiest row to 17° on the hardest (course: 15°) | Fine-tune on ramps only, to see what ramps need |
| `Stairs` | Narrow walled lanes (0.77 to 1.5 m) with stairs up to a landing and down again. From 2 steps of 6 cm on 34 cm treads to 5 steps of 21.5 cm on 24 cm treads (course: 5 × 20.3 cm on 24 cm) | Fine-tune on stairs only, up and down |
| `Open` | Endless lanes with every part of the course in random order: ramps, stairs, step-over beams (straight, diagonal, V), the door sill and door posts. Lanes 0.77 to 2.44 m wide. Of the 11 lane columns, 3 are all stairs and 2 all ramps | **The generalist.** One model for the whole course; fine-tune the base here |
| `Rough` | Open fields of realistic rough ground: bumps up to 4 cm, rolling ground, slopes up to 14°, curbs up to 8 cm | Robustness to floors that aren't perfectly flat |
| `VeryRough` | Open fields much rougher than anything expected: 12 cm bumps, 27° slopes, 20 cm waves and steps, scattered blocks | Stress test; optional extra robustness |
| `Competition` | The competition course itself, from the organizers' CAD. Robots start anywhere along it | The last fine-tune, and the place to test |
| `<Task>-Crouch` (e.g. `Open-Crouch`) | The same world as `<Task>`. A quarter of the robots stand still (instead of a tenth), and 60% of those are told to crouch, down to a 0.42 m pelvis height | Add crouching to a model that already walks there |

On every row of a lane world the parts get harder, and robots move up a row when they cover 3.5 m, down when they cover less than half of what they were told. In lanes most robots are told to walk along the lane (either way); on `Flat`, `Rough` and `VeryRough` in any direction.

What each robot is doing at any moment while training: walking a commanded velocity (90%), standing still (10%). Arms are moved by random motion instead of the policy for half of the standing time and 5% of the walking time (as the IK will do for button presses).

**Older tasks** (kept in `g1_comp/env_cfgs.py`; their models don't run on the tasks above, and the other way round):

| Task | World | Status |
|---|---|---|
| `G1-Comp-Flat` | Flat ground, walking only | Replaced by `Flat`. Never trained beyond a speed test |
| `G1-Comp-Rough` | mjlab's rough mix (slopes, bumps, waves) with wide pyramid stairs up to 23 cm. Standing (30%), crouching and arm takeover (30%) phase in on a fixed schedule, iterations 500 to 2,000 | Replaced by `Open`. Runs `rough1` and `rough2` never learned to walk here: the extra skills arrived before the robots could walk |
| `G1-Comp-Course` | The competition course, with the `G1-Comp-Rough` robot setup | Replaced by `Competition` |
| `G1-Comp-Crouch-Test` | Flat, 60% of robots standing, crouching and arm takeover from the start | Quick crouch check. `models/g1_comp_crouch/model_799.pt` came from it: crouches, doesn't walk |
| `Unitree-G1-Flat`, `Unitree-G1-Rough` | Unitree's original tasks, no changes (Flat has no height map) | `models/g1_walk/` came from `Unitree-G1-Flat` |

The earlier `G1-Flat-HeightMap`, `G1-Rough-HeightMap`, and
`G1-Open-HeightMap` tasks share 791 actor inputs; their checkpoints work with
each other. The Open variant uses the original policy layout on Open's lanes;
`G1-Course-HeightMap` loads the same policy on the CAD course for route
evaluation. The new `Flat`/`Open`/`Competition` family has 793 actor inputs
and uses a foot-relative map, so its checkpoints cannot be loaded directly into
the earlier height-map tasks or vice versa. `G1-Comp-*` is a third, separate
family with crouch and arm-control inputs.

### The training plan

1. **Base: `Flat`, about 3,000 iterations.** Walks after about 500; by 3,000 the curves are flat (10,000 would add nothing). One base model for the whole team.
2. **Generalist: `Open --from <base>`.** One model that does ramps, stairs, beams and the door. This is the competition model: the robot can't switch models mid-course.
3. **Polish: `Competition --from <generalist>`**, a few hundred to a thousand iterations, then test there.
4. **Crouching, if needed: `Open-Crouch --from <generalist>`**, then `Competition-Crouch`.

`Ramp` and `Stairs` are for working on one part at a time: fine-tune the base there to find out what that part needs (rewards, speeds, how far up the rows robots get), then bring what you learn into `Open`. A model fine-tuned only on `Stairs` forgets ramps, so the specialists are for learning, not for the competition.

How to tell a stage is done: on `Flat`, *Mean episode length* at 1000 and *track_linear_velocity* above 0.7. On the lane worlds, *Curriculum/terrain_levels* stops climbing; rows 8-9 are a little harder than the course.

### Train on Google Colab

Open [`colab/train_g1.ipynb`](colab/train_g1.ipynb) in Colab (File → Open notebook → GitHub, or upload it), pick a GPU runtime, and run the cells top to bottom. It installs the same versions as the Docker image, keeps the runs on your Google Drive, continues after a disconnect, and records a video of the result. It runs the code that is pushed to GitHub, so push first. The notebook says how many robots fit on each Colab GPU.

[`colab/train_blind_recover.ipynb`](colab/train_blind_recover.ipynb) is the same kind of notebook for `G1-Blind-Recover`: it continues a blind checkpoint (by default `models/g1_walk/model_12400.pt`) for 2,000 iterations, with the robots split evenly across flat, ramps, and obstacles. Set `FROM` to another `model_<N>.pt` with the same 98/113 layout to resume that file, and `START_TERRAIN_LEVEL` to `0`–`9` to put every robot on that curriculum row at the start. The robot count has to be a multiple of 3 (4095, or 2046 on a free T4). It logs to Weights & Biases (`humanoid-locomotion`) using a Colab secret named `WANDB_TOKEN`. From a terminal:

```bash
python scripts/train.py G1-Blind-Recover \
  --from models/ft/model_14800.pt \
  --start-terrain-level 4 \
  --env.scene.num-envs 4095
```

### What the new tasks do differently from the G1-Comp-* ones

- **No skills ramp.** The old tasks switched on standing (30%), crouching and arm takeover (30%) between iterations 500 and 2,000 whether or not the robots could walk yet. In both long runs they couldn't, and episode length fell from there (`rough2`: 277 steps at iteration 2,000, 118 at 5,000). Now standing is 10% from the start, crouching lives in the `-Crouch` tasks, and the arm takeover happens mostly while standing.
- **The arm takeover no longer drifts.** While the arms are overridden the policy's own arm outputs do nothing, so nothing held them in place and they wandered (`rough2`'s symmetry number went from 0.002 to 0.76 as the takeover came in). A small penalty (`arm_idle`) now keeps them near the default pose.
- **Height map relative to the feet** (`scan.py`). Each value is the ground height at that point minus the height of the soles: 0 on flat ground, 0.2 for a 20 cm step. The old one was "pelvis height above the point". **On the robot:** map height at the point − (pelvis height in the map − pelvis height above the soles from the leg joints); points with no data read 0.
- **Fixed input scale for the map, the crouch command and the arm flag** (`policy.py`). RSL-RL rescales inputs by their running spread, which is near zero for the map on flat ground and exactly zero for a crouch command that never changes. A `Flat` model would then see its first stairs as numbers 5-20× larger than anything before. These inputs now have the same scale in every task, and a new network starts with zero weight on the map.
- **Lane commands and curriculum** (`lanes.py`). In lane worlds 90% of robots are told to walk along the lane (heading off by up to ±14°, plus sideways speed, as an operator would steer). Robots move up a row after covering 3.5 m from where they started.
- **Speeds stay at the course's.** Forward up to 1.0 m/s on open ground and 0.8 m/s in lanes; Unitree's task widens to 2 m/s after 5,000 iterations.
- **30% of robots get a fixed turning rate** (a joystick) instead of a heading to face. Unitree: all get a heading.
- **Fewer contact checks** (see `tasks.py`, `LEGS_ONLY_WORLD_CONTACT`). Only the legs and feet can touch the world; the upper body still collides with the robot itself.

### Saved models

| Where | What | In git? |
|---|---|---|
| `training/models/` | Models we keep and share. To share one, copy it here. | yes |
| `training/logs/rsl_rl/<experiment>/<date>_<run name>/` | Everything a training run writes | no |

What's in `training/models/` now:

| File | Task | Does |
|---|---|---|
| `models/g1_comp_crouch/model_799.pt` | `G1-Comp-*` | Stands and crouches on command (down to ~0.56 m), even with the arms moving. **Doesn't walk.** |
| `models/g1_walk/model_<N>.pt` (N = 500 … 12400) | `Unitree-G1-Flat` | Unitree's flat walking demo. The early ones show how learning progresses |
| `models/best_g1_flat_heightmap/model_1999.pt` | `G1-Flat-HeightMap` | Earlier flat walking policy with the 693-point height map |
| `models/best_g1_rough_heightmap/model_5996.pt` | `G1-Rough-HeightMap` | Earlier rough-terrain policy; default for the route evaluator |
| `models/g1_mixed_noisy_heightmap_v3/model_13200.pt` | `G1-Mixed-Noisy-HeightMap-v3` | 10992 fine-tuned for 2,208 of 5,000 iterations (510 robots) with the actor reading the noisy elevation map. Same 791-input layout as 10992, so it runs on the walk controller |

What a training run's folder holds:
- `<experiment>` is the task's configured log name, for example `flat`, `open`,
  `g1_flat_heightmap`, `g1_rough_heightmap`, `g1_comp_rough`, or `g1_velocity`.
- `model_<N>.pt`: a saved model every 100 iterations, plus the last one. **This is what you watch or continue from.**
- `policy.onnx`: the latest model, exported for the robot.
- `params/`: every setting the run used.
- `events.out.tfevents...`: the learning curves.

### Is training working?

Learning curves: run this, then open <http://localhost:6006>:

```bash
tensorboard --logdir logs/rsl_rl --bind_all
```

- *Mean episode length* going up: the robot falls less. If it drops to about 15 steps and stays there, it learned to fall on purpose; stop the run and investigate.
- *track_linear_velocity* going up: it's learning to walk.
- *Curriculum/terrain_levels* going up (0–9): it's handling harder terrain.
- *Curriculum/assist/weight_share* (only with the assist force on): share of the robot's weight the assist force carries. Should fall to 0 as terrain levels pass 4; if it stays at the top, the robots are leaning on it.
- *Episode_Reward/foot_on_edge* and *foot_stumble*: small negative numbers; closer to 0 means safer steps.
- *Mean symmetry loss* in the log: how differently the policy acts on mirrored situations (only reported, not trained on). Should shrink.
- To test a model while training continues, watch the newest `model_<N>.pt` with `--num-envs 4`.
- For numbers instead of eyeballing (crouch accuracy, walking speed):

  ```bash
  python scripts/eval_policy.py --task Open --checkpoint <model_<N>.pt>
  ```
- Training stops if the laptop sleeps or shuts down, or Docker Desktop quits. You lose at most the last 99 iterations.

### Long runs on the cluster

Thousands of iterations with 4096 robots go on the H100 cluster with Slurm. See [`cluster/README.md`](cluster/README.md).

### Where things are

| Path | What |
|---|---|
| `training/scripts/` | `play.py`, `train.py`, `eval_policy.py` (crouch and walking numbers), `check_task.py` (builds a task and steps it without a model, to check it works), `check_features.py` (checks the sim-to-real features below are wired right; run after changing them), `view_world.py` (pictures of a world), `record_video.py` (video of a model, no viewer needed) |
| `training/g1_comp/` | Our tasks. New ones: `tasks.py` (main settings are the constants at its top), `worlds.py` (the 3D worlds), `lanes.py`, `scan.py`, `policy.py`, `camera.py`. Older `G1-Comp-*` ones: `env_cfgs.py`, `terrains.py`. Shared: `sensors.py`, `mdp.py`, `commands.py`, `actions.py`, `map_noise.py`, `symmetry.py` |
| `training/colab/` | The Google Colab notebooks |
| `training/models/` | Saved models we share |
| `training/logs/` | Training runs (not in git) |
| `training/cluster/` | Slurm scripts |
| `training/unitree_rl_mjlab/` | Unitree's code (a git submodule, never edited) |
| `sim/competition/` | The competition course for MuJoCo, its 1 cm height map, and the measured dimensions ([README](../sim/competition/README.md)) |
| `tools/cad/` | Rebuilds the course from the organizers' CAD |

To see the course alone, run this from the `humanoid` folder (`--spawn stairs` adds a standing G1):

```bash
python3 sim/competition/view_course.py --no-robot
```

### What the older G1-Comp-* tasks change, and why

These tasks build on Unitree's `Unitree-G1-Rough`. The new tasks above use a
foot-relative map instead; see `scan.py` and the comparison above.

- **Height map (`sensors.py`).**
  - A 1.6 × 1.0 m grid of 33 × 21 points (5 cm spacing) around the robot, from 0.5 m behind to 1.1 m ahead, turning with its heading.
  - Each value is the pelvis height above that point in meters, clipped to [−1, 2]. −1 means too tall to climb.
  - The rays start 2 m above the pelvis. Unitree's start at pelvis height, so stairs and walls taller than the pelvis looked like holes.
  - **On the robot, perception must provide exactly this.**
- **Foot clearance (`mdp.py`).** Measured above the ground under each foot. Unitree's measured from world height zero, which punished being up the stairs.
- **Crouch (`commands.py`).**
  - A pelvis-height command from 0.785 m down to 0.42 m. It's only used while standing still and changes by at most 0.25 m/s.
  - The matching crouch pose is added to the leg targets, so the robot only has to balance and correct. **The robot-side code must add the same offsets** (`crouch_leg_pitch`).
- **Arm motion (`actions.py`).**
  - About 30% of the time, the arms follow random motion instead of the robot's own commands. This teaches the legs to keep balance while the IK uses the arms.
  - A 0/1 input tells the robot when this is happening. **On the robot, set it to 1 while the IK drives the arms.**
- **Sim-to-real features.** Settings are constants at the top of `env_cfgs.py`; papers and pages in the table below.
  - **Map noise (`map_noise.py`).** The policy sees the scan the way a SLAM map gets it wrong (the critic sees it clean; off in `play.py`):
    - *per-episode shift:* the whole map off by up to ±2 cm sideways/forward and ±3 cm up/down, fixed for one robot's life (drift, calibration);
    - *per point:* every cell, every step, up to ±3 cm (LiDAR noise);
    - *missing:* 2% of cells each step;
    - *delay:* 0–60 ms old;
    - *blink:* the whole map gone for 0.1–0.3 s, about every 20 s.
    - **On the robot, fill missing cells and dropouts with "flat ground at the feet": the pelvis height above the soles.**
  - **Assist force (off by default).** An upward push on the pelvis carrying up to 50% of the robot's weight, fading to 0 as the robots' average terrain level reaches 4. Training on `G1-Comp-Rough` only. Turn it on with `G1_COMP_ASSIST=0.5`.
    - *Why it's off:* in a 512-robot laptop run (`rough1`, 3,000 iterations), no robot ever got past level 0. So the force stayed at 50% the whole run, and the robots fell once `play.py` took it away.
    - *Untested:* neither paper compares a run without it for this kind of force. A2CF's force pushes mostly sideways and is randomly switched off 20% of the time (p.3).
    - *To find out:* compare a plain run with an `ASSIST=0.5` run on the cluster (see `cluster/README.md`).
  - **Mirror augmentation (`symmetry.py`).** PPO also trains on every sample mirrored left↔right. If you add an observation, add its mirror rule there (it stops with an error otherwise).
  - **Command delay and motor gains.** Joint commands arrive 0–30 ms late, and each joint's PD gains are scaled 0.9–1.1; both drawn per episode. Training only: `play.py` and `eval_policy.py` show the nominal robot.
  - **Steadier torso.** Torso tilt-rate penalty doubled (−0.05 → −0.1): the LiDAR is in the head.
  - **Unsafe stepping.** Small penalties per foot per step: −0.2 for standing on a step edge (more than 5 cm between neighbouring points under the sole), −0.3 for a foot pushed sideways by the ground (a toe hitting a riser). Our 24 cm treads leave 3.5 cm around the foot. Small on purpose: climbing still pays more than the penalty costs. If *foot_on_edge* stays large and robots stop climbing stairs, lower `EDGE_WEIGHT`.
  - **Continuing a model trained before these features** (e.g. `models/g1_comp_crouch/model_799.pt`) works. The critic's contact-force input changed frame (world → robot heading), so it re-adapts over the first iterations.
- **Skills ramp.** Standing still, crouching and arm motion phase in from iteration 500 to 2,000, after walking. Starting with them all on made the young robot learn to fall instead. When continuing a run, the ramp starts over (see the table above).
- **Starting exploration.** PPO's initial action noise is 0.5 instead of Unitree's 1.0, for the same reason.
- **One GPU per run.** Our `train.py` only works on one GPU; with several (`--gpu-ids`), the worker processes don't see our tasks.

### Why each sim-to-real feature (papers, PDF page numbers)

| Feature | Paper | Result | Page |
|---|---|---|---|
| Map noise, delay | Gallant, arXiv 2511.14625 | Real G1: without LiDAR noise/delay in training, success "drops significantly" on ground terrain | p.4 (model), p.8 (Fig. 6), p.13 (failures) |
| | VB-Com, arXiv 2502.14814v2 | At 100% map noise: 80.5% of goals when trained with noise vs 48.7% without (sim) | p.8, Table II |
| | Miki et al. 2022, arXiv 2201.08117 | Per-point / per-episode noise scopes; three noise conditions | p.12 |
| Assist force (off by default) | A2CF, arXiv 2506.23125 | G1 29-DoF, stairs to 23 cm: top terrain level at ~4k iterations vs ~10k. Their force is mostly sideways, randomly switched off 20% of the time | p.6 (Fig. 4 on p.5); p.3, p.5 |
| | Watch Your Step, arXiv 2610.29612 | The schedule we use (50% → 0 by level 4), with 8,192 robots; no comparison without it | p.4 |
| Mirror augmentation | Mittal et al. 2024, arXiv 2403.04359 | Higher return (15.5 → 17.5), far more symmetric; fewer perception failures on hardware | p.6, Table I |
| Command delay | arXiv 2610.32277 (mjlab, sim only) | 40 ms delay: 95% survive vs 15% without delay training | p.1, p.4 |
| Motor gains | Harbin HPC 2503.00692; Gallant | Standard ±20% (we use ±10%) | p.5 Table I; p.13 |
| Steadier torso | Gallant; UniPoint, arXiv 2609.23666 | Torso tilt and vibration degrade the LiDAR map | p.8; p.7 |
| Map blink | CAP, arXiv 2609.11553 | Small but positive: 97.9% vs 97.5% under noise; recovers faster when blind | p.18, Table A8, Fig. A1 |
| Unsafe stepping | arXiv 2603.07928 (G1 + Mid-360) | Near-100% safe steps on stairs in sim; learned faster than without | HTML version, Sec. IV |
