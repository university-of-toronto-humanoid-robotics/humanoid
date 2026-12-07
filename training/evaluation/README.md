# Competition course evaluation

This runs a compatible G1 height-map checkpoint through the competition course
along the predetermined outbound and return route in `mobility_route.json`. A
pure-pursuit-style look-ahead controller turns the route into velocity commands;
bounded PI feedback adjusts forward speed when the robot persistently lags the
route target; proportional feedback adjusts yaw. The forward boost is limited
to 0.15 m/s above the route target and remains inside the policy's 0.8 m/s
command range.
Pass `--skip-a1` to either competition evaluation script to remove A1 from the
outbound and return routes; the route then goes directly from P4 to A2.

## Run with a checkpoint

From the repository root, activate the mjlab environment and move to `training/`:

```bash
source .venv-mjlab/bin/activate
cd training
```

For Viser, run the evaluator and open the local URL it prints:

```bash
python scripts/eval_course_route.py --viewer viser \
  --checkpoint models/old/best_g1_rough_heightmap/model_5996.pt
```

To view the simulated head camera and its moving green ground-footprint outline:

```bash
python scripts/eval_course_route.py --viewer viser --head-camera \
  --checkpoint models/old/g1_open_heightmap/model_10992.pt --no-log
```

Open **Controls → Camera Feeds** for RGB/depth. The **Camera ground footprint** checkbox
under **Mobility route** controls the green outline. It projects the camera's
field of view onto the nearby ground; walls and obstacles may occlude parts of
the actual image.

On macOS, use `mjpython` for a local MuJoCo window:

```bash
mjpython scripts/eval_course_route.py --viewer native \
  --checkpoint models/old/best_g1_rough_heightmap/model_5996.pt
```

Replace the checkpoint path with any checkpoint from the compatible
`G1-Flat-HeightMap`, `G1-Rough-HeightMap`, `G1-Open-HeightMap`, or
`G1-Open-Maze-HeightMap` family. The evaluator uses `G1-Course-HeightMap`, which
has the same policy observation and action layout.

| Argument | Meaning |
|---|---|
| `--checkpoint PATH` | Model to evaluate; defaults to `models/old/best_g1_rough_heightmap/model_5996.pt`. |
| `--viewer OPTION` | `viser` (browser, default), `native` (local MuJoCo window), or `none`. Use `mjpython` with `native` on macOS. |
| `--head-camera` | Add the simulated head camera and show its RGB/depth feeds in Viser. `G1_FPV=1` also enables it. |
| `--route PATH` | Route JSON; defaults to `evaluation/mobility_route.json`. |
| `--start-waypoint ID` | Spawn before an outbound waypoint such as `P8`; omit to start at `S`. |
| `--start-lead-m N` | Spawn this many metres before the waypoint along the route (default `0.5`; use `0` for the exact waypoint). |
| `--max-seconds N` | Simulated-time limit; defaults to 300 seconds. |
| `--output DIR` | Results directory; defaults to `logs/route_eval/<timestamp>/`. |
| `--no-log` | Visualize without saving evaluation files. |
| `--simplified` | Replace corner-smoothing with straight walks and in-place turns. Forward speed and yaw are never commanded together. The same flag works on the student evaluator. |

With logging enabled, the evaluator saves step-by-step CSV data, a JSON trial
summary, and a copy of the route. The route waypoints can be edited in
`mobility_route.json`. For targets near walls, `x`/`y` remain the estimated
target-circle centre while optional `path_x`/`path_y` move the route point
inside that circle. The preview marks the centre with an X and the route point
with a coloured dot. The clearance check measures the robot centre in 2D;
it does not guarantee full-body clearance.

**Map input:** The policy currently receives a ground-truth terrain height map
from simulation. Observation noise and mapping errors are disabled in this
evaluation.

## Evaluate a distilled student

The student evaluator uses the same competition course, route, velocity
controller, and viewers. It loads a BC or DAgger `student_*.pt` checkpoint;
the separate `demos_*.pt` file is not needed for playback.
The same `--start-waypoint`, `--start-lead-m`, and `--simplified` options work for the student.
Starting before an obstacle gives its map history time to fill in.

From `training/`, choose a map mode in Viser:

```bash
python scripts/eval_student_course_route.py \
  --checkpoint /path/to/student_1000.pt --map-mode corrupted --viewer viser
python scripts/eval_student_course_route.py \
  --checkpoint /path/to/student_1000.pt --map-mode clean --viewer viser
python scripts/eval_student_course_route.py \
  --checkpoint /path/to/student_1000.pt --map-mode corrupted-mid-leg-cap --viewer viser
```

On macOS, replace `python` with `mjpython` and use `--viewer native` for a
local MuJoCo window. Add `--no-log` to visualize without writing results.
The script also accepts `--viewer none`, `--route`, `--max-seconds`, `--seed`,
and `--output`, as in the expert evaluator. Logged results go under
`training/logs/student_route_eval/` by default.

`corrupted` uses the same 3 Hz, partially observed, noisy elevation mapping
and noisy joint observations as student training. The map has no fixed startup
delay. In Viser, magenta points show the current height map passed to the
policy, while orange points lie within the 0.6 m LiDAR self-filter radius.
Orange marks the radius, not necessarily cells filled from foot height. The
Student map panel reports the map's height range. Missing terrain near
the robot may still appear flat because the mapper falls back to the feet's
estimated floor height. `corrupted-mid-leg-cap` keeps that noise and history
but caps surface heights at the midpoint between the pelvis and the average
knee-joint height, measured from the current robot pose.
It is an evaluation diagnostic; the policy was trained without this cap.
For FPM checkpoints, Viser shows the two current 7×7 foothold crops by default.
Use **FPM foothold crops → Show full current map (diagnostic)** to compare them
with all 693 policy map samples. The crop panel reports what fraction came from
measurements, foot-height fallback, or inpainting.
`clean` supplies the exact current scan in all five CNN map channels as a
diagnostic upper bound. Map-only students use the 3,679-input observation
layout and 29 joint actions.

A depth checkpoint such as `models/RPL/student/depth/student_2000.pt` is
detected from its 7,775-value observation. The evaluator then adds the
training camera: a 64×64 depth image on the torso, pitched 65° down, with the
same clipping, pixel noise, dropout, and 0–1 step delay used in distillation.
Viser shows that image under **Controls → Camera Feeds**, and the green ground
footprint follows this camera. The checkpoint's saved map settings are used
for `corrupted` and `corrupted-mid-leg-cap`. `--head-camera` still adds the
separate RGB head camera and does not replace the policy depth input.
