# Train and run the G1

The original height-map policy and the new competition tasks are both available.
For native Apple Silicon setup, see [the Mac guide](../docs/native-macos.md).
For the existing rough height-map checkpoint on a fixed Mobility Trial route,
see [evaluation/README.md](evaluation/README.md).
For course-wide PPO fine-tuning of the five-map student, see
[COMPETITION_FT.md](COMPETITION_FT.md) and the dedicated
[Colab notebook](notebooks/train_competition_ft.ipynb).

Two Colab notebooks serve different policy families:

- [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) signs in to GitHub,
  clones the selected branch, then lists its registered training tasks. It offers
  compatible bundled or Drive checkpoints and W&B logging.
- [colab/train_g1.ipynb](colab/train_g1.ipynb) trains the new `Flat`, `Open`,
  `Competition`, and related tasks. Keep checkpoints within the same task family.

### Foothold-patch student experiment

[`notebooks/train_student_fpm.ipynb`](notebooks/train_student_fpm.ipynb) starts a
new five-expert BC then DAgger run from the flat, ascend, descend, ramps, and
obstacles expert checkpoints. It does not load the previous student. The
foothold predictor uses the student's 214-value non-map state to predict the
next two landing XY positions. At each control step, the student crops two
7×7 patches from each of its five noisy height maps, aligning historical scans
with the current predicted positions. The temporal policy still outputs the
same 29 joint actions. Full noisy maps are retained in imitation replay so
that patches can be recropped after each predictor refit.

The predictor is fitted to actual future foot contacts collected during the
expert BC rollouts and student DAgger rollouts. It is refitted on recent
contacts at update 1 and every `--fpm-refit-every` updates (default 50).
Weights and separate demonstration files are saved under
`logs/student_fpm/<stage>/<run>/checkpoints/` in MyDrive when using Colab.
The five experts receive equal exposure. The notebook can run BC, DAgger, a
joint BC then DAgger run, or resume a compatible foothold run. Existing student
checkpoints have a different observation layout and cannot initialize this
actor. Playback and course evaluation accept the new checkpoints by their
`student_kind` metadata.

### Depth-augmented student experiment

[`notebooks/train_student_depth.ipynb`](notebooks/train_student_depth.ipynb)
replicates the BC/DAgger Colab workflow for five experts (ascend, descend, ramps, obstacles, and flat) with depth-specific scripts,
checkpoint selectors, and smaller defaults. The underlying
`scripts/train_student_depth_bc.py` and `scripts/train_student_depth_dagger.py`
run a separate BC/DAgger student that keeps the existing five 33×21 map frames
and proprioception history, and adds one 64×64 depth frame. The depth camera is
fixed to the torso at 65° below torso forward with a 42° square field of view.
The camera mount pitch is sampled independently on episode reset from a
65°-mean Gaussian with 1.5° standard deviation and clipped to 61–69°.
Mount roll/yaw offsets use 0.75° standard deviations clipped to ±2°.
This randomizes the simulated camera orientation, not a robot head joint.
Valid depths are clipped to **0.2–5 m** and divided by 5; invalid returns
become far range. The 65° mount and 42° vertical field of view aim rays from
roughly 44° to 86° below torso forward, so the visible ground is normally
within a few metres. The 5 m cap preserves distances to walls and remains
useful when the torso tilts. This is a training range, not a claim about the
physical camera's calibrated range.
Training adds per-pixel Gaussian noise (2 cm standard deviation, clipped to
±4 cm), replaces 3% of pixels with zero (8% in the outer five-pixel border),
replaces 1% of whole frames with zero, and delays the depth term by 0–1 policy
step (0–20 ms at 50 Hz). A four-block CNN produces a 128-value depth embedding; the
existing temporal map encoder produces another 128 values. Together with the
214 state values, the policy MLP receives 470 latent values and outputs the
same 29 joint actions. The new observation has 7,775 values. Old student
checkpoints and replay demos cannot initialize or resume this actor.

Run from `training/` with the same expert arguments as the original student
scripts. For example, a small four-expert BC smoke run is:

```bash
python scripts/train_student_depth_bc.py --profile four --device cuda:0 \
  --num-envs 40 --updates 10 --rollout-steps 24 --batch-size 64 \
  --teacher-ascend models/RPL/ascend/model_v5_1998_best.pt \
  --teacher-descend models/RPL/descend/model_v2_3496_best.pt \
  --teacher-ramps models/RPL/ramps/model_v2_3498_best.pt \
  --teacher-obstacles models/RPL/obstacles/model_1998.pt
```

Use `train_student_depth_dagger.py` with the same teacher arguments and
`--init-mode bc-weights --bc-checkpoint <depth-student-BC.pt>` to continue in a
new DAgger run; it also accepts the original trainer's scratch, student-weights,
BC-with-demos and full-resume options. The new scripts default to 8,000 replay
samples per terrain (instead of 50,000) because each depth-bearing observation
is much larger. They save under `logs/student_depth_distill/<stage>/` unless
`--run-dir` is set. Start with few environments: rendering depth for every
parallel robot increases GPU work and memory. The ramp teacher is the corridor
expert `models/RPL/ramps/model_v2_3498_best.pt`.
Evaluate one on the competition route with
`scripts/eval_student_course_route.py`. The script selects this actor when the
checkpoint reports 7,775 observations and attaches the same 64×64 depth camera.

### RPL terrain experts

The opt-in ROS-like elevation-map prototype for a future student is documented
in [g1_comp/student_mapping/README.md](g1_comp/student_mapping/README.md). It
has a CPU/GPU observation check; DAgger training is not part of this prototype.

`RPL-Ascend-Stairs`, `RPL-Descend-Stairs`, `RPL-Ramps`, and `RPL-Obstacles`
use the same 791 actor inputs, 806 critic inputs, 29 joint actions, and MLP
as `G1-Flat-HeightMap`. Each is a one-way lane with a 10-row terrain curriculum;
reaching the far side ends the episode and promotes the terrain level. Stairs
start below or above the steps according to the task. Obstacles contain the
course-style beams and door sill. Stairs and ramps keep
`G1-Rough-HeightMap` rewards; obstacles keep `G1-Open-HeightMap` rewards,
including its beam-clearance and arm-posture terms. The existing height-map
scan noise is retained during training, matching `G1-Flat-HeightMap`.
Training uses a grid of independent tiles, one feature per robot. Playback shows
only one tile, so an ascending stair does not lead into a second tile's lower floor.
The generated walled lanes, including all four RPL tasks, penalize robot contact
with corridor walls and doorway panels (reward weight −3). The contact sensor
excludes floors, stair treads, ramps, sills, and step-over beams. Existing
checkpoints keep the same observation and action layout. The corridor ramp
expert is `models/RPL/ramps/model_v2_3498_best.pt`.

The four RPL tasks also have two separate foot safety penalties. `penalty_stumble`
returns 1 for a control step when either foot's world-frame net terrain contact
force has `F_xy > stumble_ratio * |F_z|` and total force is at least 5 N. It
includes ground, steps, sills, beams, and walls, but excludes robot self-contact.
The default ratio is 4.0 and the reward weight is −10.0 for all four tasks,
including both stair experts. The 0.5 ratio used by
RPL is available for comparison; ordinary horizontal traction can trigger it.
`penalty_foothold` tests 50 points per sole with vertical ground-truth rays.
For each contacting foot (`F_z > 1 N`), a point more than 5 cm above terrain
is unsupported. The total across both feet is divided by 50, so its unweighted
value ranges from 0 to 2. Its default weight is −1.0 for all four tasks. The settings live in
`g1_comp/rpl.py` as `stumble_enabled`, `stumble_ratio`, `stumble_weight`,
`min_contact_force`, `foothold_enabled`, `foothold_epsilon`,
`foothold_contact_force`, and `foothold_weight`. Reward and metric names are
`Episode_Reward/penalty_stumble`, `Episode_Reward/penalty_foothold`,
`Episode_Metrics/stumble_rate`, `Episode_Metrics/stumble_positive_steps`,
`Episode_Metrics/unsupported_sole_samples`, and
`Episode_Metrics/traversal_success`. Reward weights are multiplied by the 0.02 s
RL step, so do not transfer RPL's −50 directly. The 100 extra sole rays per
robot may increase training cost; check throughput and memory on a small GPU
run before scaling up.
The force ratio and sole test follow the
[RPL reward wrapper](https://github.com/amazon-far/RPL/blob/main/rpl_training/terms/reward.py)
and [Holosoma locomotion terms](https://github.com/amazon-far/holosoma/blob/main/src/holosoma/holosoma/managers/reward/terms/locomotion.py),
with explicitly configurable thresholds and weights.

`RPL-Descend-Stairs` additionally rewards consecutive supported contacts on its
descending treads and the bottom landing. A tread counts after at least 50% of
the sole samples match its top surface and upward foot force persists for 0.20 s.
Contact shaping ends after 0.30 s; each qualified tread pays a one-time 0.5
bonus in the dt-scaled reward. A later landing can advance the target after
sustained support, but skipped treads earn no credit. The policy observations,
curriculum, and forward-traversal termination are unchanged. Inspect
`Episode_Reward/sequential_tread_contact`, `Episode_Metrics/clean_descent`,
`Episode_Metrics/tread_completion_rate`, and `Episode_Metrics/skipped_treads`
in W&B. Clean descent requires credited contact on every tread before reaching
the far landing. In fixed-level Viser playback, a green marker shows the
current target tread. The existing contact sensor gives net force per foot;
the sole position and terrain height identify the likely supporting tread.

`RPL-Descend-Slower` copies `RPL-Descend-Stairs` with three reward-weight
changes: `penalty_stumble` is −2 instead of −10,
`sequential_tread_contact` is 5 instead of 1, and `soft_landing` is −0.003
instead of −0.001. Its command speeds, terrain,
observations, actions, and curriculum are identical. It appears in the Colab
RL training notebook after the branch containing it is loaded. Its training
runs save under `logs/rsl_rl/rpl_descend_slower/`.

To compare a baseline and a newly trained stair policy on identical level,
terrain seed, and forward command, run from `training/`:

```bash
python scripts/eval_rpl_safety.py \
  --task RPL-Ascend-Stairs --terrain-level 9 --seeds 42 43 44 \
  --baseline models/RPL/ascend/model_2498.pt \
  --candidate path/to/new_model.pt
```

The script writes a JSON report under `logs/rpl_safety_eval/` with success,
falls, stumble-positive steps, unsupported sole samples, mean forward speed,
and the fraction of steps below 0.05 m/s. Use `--task RPL-Descend-Stairs` for
descent and `--stumble-ratio 0.5` to compare thresholds under the same test.
An omitted candidate measures just the baseline.

### CNN ascending-stair expert

`G1-CNN-Flat-HeightMap` is the flat walking starting task for this CNN actor.
It uses `G1-Flat-HeightMap`'s exact environment configuration, including its
rewards, commands, observations, noise, actions, and randomization. Only the
actor architecture and experiment name differ. Its CNN actor and PPO/critic
configuration match `RPL-CNN-Ascend-Stairs`, so a checkpoint trained on the
flat task can initialize that stair task with `--from`. The flat task's
checkpoints save under `logs/rsl_rl/g1_cnn_flat_heightmap/`. The old flat MLP
checkpoint cannot initialize either CNN task.

`RPL-CNN-Ascend-Stairs` reuses the `RPL-Ascend-Stairs` world, command
distribution, terrain curriculum, 29 joint actions, and 791/806 actor/critic
observation layouts. Its actor encodes the last 693 actor values (the 33 × 21
height map) with two 16-channel 4 × 4 stride-2 convolutions, projects the
640 features to 128, concatenates the other 98 inputs, then applies an
ELU MLP with layers 512, 256, 256, 128. The critic stays an MLP. The
checkpoint and exported ONNX policy therefore require this task's CNN actor;
an MLP stair checkpoint cannot be used with `--from`.

The separate reward configuration in `g1_comp/rpl_cnn.py` starts from the
[RPL stair expert weights](https://github.com/amazon-far/RPL/blob/main/rpl_training/config_values/reward.py)
and [reward definitions](https://github.com/amazon-far/RPL/blob/main/rpl_training/terms/reward.py).
It includes velocity tracking, foot contact and support, stability, effort,
posture, and failure penalties. The stumble weight is −50 with an explicit
0.5 horizontal-to-vertical force ratio and a 5 N noise cutoff. This is much
stronger than the existing RPL task's −10/4.0 setting; check stair approach
behavior before a large run. The contact-pattern penalty is present with zero
weight until double-support statistics justify enabling it. The tagged effort,
foot, and neutral-arm penalties start at 0.1 scale and change with mean episode
length using [RPL's expert curriculum](https://github.com/amazon-far/RPL/blob/main/rpl_training/config_values/curriculum.py).
Reward weights are multiplied once by mjlab's 0.02 s control step. The
neutral-arm terms, 5 N stumble cutoff, ground-truth terrain-height convention,
and absence of manipulation references are intentional adaptations; the
task is not an exact RPL reproduction. Existing scan noise remains in the actor
observation, while foothold reward uses ground-truth rays. `Episode_Reward/*`
logs weighted contributions; `Episode_Metrics/raw_*` logs unweighted values,
along with contact/sliding, velocity error, air time, and `penalty_scale`.
Terrain level, termination reasons, and traversal success use existing logs.
Stumble is a horizontal-force proxy for riser impacts, not a riser-only contact
counter. This ascent-only task has no descent success metric.

From `training/`, inspect the untrained task on a Mac with:

```bash
python scripts/play.py RPL-CNN-Ascend-Stairs --terrain-level 9 \
  --viewer viser --device cpu --num-envs 1 --agent zero
```

Select `RPL-CNN-Ascend-Stairs` in the GitHub-source Colab notebook to train
from scratch; the notebook discovers registered tasks from the selected branch.
Run a small GPU smoke test before increasing parallel environments because
the per-foot contact and ground-truth sole-ray rewards add cost.

From `training/` on your Mac, inspect any of them at level 0–9:

```bash
mjpython scripts/play.py RPL-Ascend-Stairs --terrain-level 9 \
  --viewer native --device cpu --num-envs 1 --agent zero
```

Replace the task name with one of the other three. To watch an existing
compatible policy walk through it, replace `--agent zero` with
`--checkpoint-file models/best_g1_flat_heightmap/model_1999.pt`.
The GitHub-source Colab notebook discovers these tasks after cloning a branch
that contains them. The Drive-source notebook still has a fixed task list.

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

`G1-Open-Noisy-HeightMap` is a separate fine-tuning task with the same Open
terrain, commands, rewards, actor and critic sizes, and 29 actions. Its actor
gets the student distillation mapper's 693-value pelvis-relative scan: a
moving 5 × 5 m map with 3 Hz updates, visibility filtering, inpainting, and
height and pose noise. The critic retains the original clean terrain scan.
The map probe also sees Open's step-over beams. In `train_colab.ipynb`, select
this task and `training/models/old/g1_open_heightmap/model_10992.pt` as the
repository checkpoint. Runs save under `logs/rsl_rl/g1_open_noisy_heightmap/`.
The mapper adds raycasting and per-environment memory, so measure GPU memory
with a small run before increasing `NUM_ENVS`.

In [the height-map Colab notebook](notebooks/train_colab.ipynb) or its
[Drive-source version](notebooks/train_colab_drive.ipynb), select
`G1-Open-HeightMap` and keep **Start from checkpoint** checked. Choose
**Repository model** and `training/models/best_g1_rough_heightmap/model_5996.pt`
for the first transfer. For another fine-tuning run, choose
`training/models/old/g1_open_heightmap/model_10992.pt`. Start with a small GPU run to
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

### RPL maze without floor obstacles

`RPL-Maze` uses one 8 m section with an open door followed by an offset wall
opening. Its floor is flat: ramps, beams, and sills are absent. Each episode
starts before the door and completes after both openings (6.8 m of forward
travel). The 10-level curriculum narrows the openings. Training holds one
section per difficulty level, but each episode's route ends in its assigned
section. Playback displays only the selected section. Episodes allow up to
60 seconds for the route's slow doorway commands. It keeps the RPL stumble and
foothold penalties and the 791-input, 29-action MLP layout,
so existing compatible checkpoints can be used to start training. It is a
separate task and does not change the four student-distillation terrains.

From `training/`, preview level 9 with an existing maze checkpoint:

```bash
python scripts/play.py RPL-Maze --terrain-level 9 \
  --viewer viser --device cpu --num-envs 1 \
  --checkpoint-file models/old/g1_maze_finetuned/model_11991.pt
```

To see the geometry alone, replace the checkpoint option with `--agent zero`.
The route and current target appear in Viser. Select `RPL-Maze` in the Colab
training notebook; runs save under `logs/rsl_rl/rpl_maze/`.

The separate [six-expert student notebook](notebooks/train_student_v2.ipynb)
adds `RPL-Maze` and `G1-Flat-HeightMap` to the existing four terrain experts.
The flat expert keeps its randomized forward, lateral, and heading commands;
the maze expert follows the doorway route. BC samples equally from all six.
In DAgger, the v2 notebook can schedule flat and maze at 25% each for the first
quarter of updates, 20.83% each for the next quarter, and all six equally for
the remaining half. The other four experts split the remaining share in each
stage. The schedule controls rollout steps, teacher labels, and replay minibatches;
the six simulator pools stay the same size so full resume preserves their
curriculum levels. A full resume continues its saved schedule. Starting from an
older checkpoint begins a new schedule at that checkpoint's update. To change
teachers or initialize six experts from a compatible four-expert student, use
`DAgger: current student weights (new run)`; it loads student weights and starts
new optimizer, replay, and curriculum state. Runs and replay files live under
`MyDrive/humanoid/logs/student_distill_v2/`, and the notebook checks that a
selected checkpoint belongs to the six-expert profile. The original
`train_student.ipynb` continues to use the four-expert profile. Until an
`RPL-Maze` checkpoint is trained, the new notebook offers the older compatible
maze checkpoint as a starting teacher; inspect its behavior before relying on
its demonstrations.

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

The camera looks steeply down, so you see the floor from about 0.5 to 2.5 m ahead and never the horizon. To try another angle: `G1_FPV_PITCH=65` in front of the command (degrees below torso forward). The viewer slider can also change the angle for a session. The [camera mount alignment note](../docs/g1-camera-mount.md) records the 47.6° model default, the preferred 65° setting, and how it relates to the ROS simulation and physical mount.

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
| `Open` | Endless lanes with every part of the course in random order: ramps, stairs, step-over beams (straight, diagonal, V), the door sill and door posts. Lanes 0.77 to 2.44 m wide. A quarter of the lanes are all stairs, a quarter all ramps | **The generalist.** One model for the whole course; fine-tune the base here |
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
| `training/colab/` | The Google Colab notebook |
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
