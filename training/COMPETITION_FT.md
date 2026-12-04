# Competition course fine-tuning

`Competition-FT` adapts the five-map DAgger student to the CAD course without
changing its observations, map simulation, action space, or network. The
existing corrupted map remains the actor's input. Train from the v4 student;
the earlier course `model_2800.pt` is not a recommended initialization.

## Benchmark first

From `training/` in the mjlab Python environment:

```bash
python scripts/benchmark_competition_ft.py \
  --checkpoints models/RPL/student/dagger/student_v4_2500.pt \
                models/RPL/student/finetuned/student_2800.pt \
  --waypoints A2 B1 C2 P8 D1 --seeds 42 43 44 \
  --segment-m 2.5 --max-seconds 45
```

The benchmark uses the existing corrupted map and normal route follower. It
writes individual trial logs and `logs/course_benchmark/results.csv`.
`segment_complete` means the robot stayed upright for the requested route
distance. Compare identical starts in both directions, then check candidate
checkpoints on the isolated RPL terrains for lost skills.

## Train

`notebooks/train_competition_ft.ipynb` runs the same script in Colab and stores
checkpoints in `MyDrive/humanoid/logs/rsl_rl/competition_ft/`. Native command:

```bash
python scripts/train_competition_ft.py \
  --init-student models/RPL/student/dagger/student_v4_2500.pt \
  --num-envs 256 --iterations 500 --rollout-steps 24 \
  --segment-lengths 2.5,5,8,full --critic-warmup 25 \
  --rehearsal-demos /path/to/demos_2500.pt \
  --logger tensorboard --run-name course_transfer
```

To retain the isolated locomotion skills during PPO, select **mixed** in the
notebook or add `--terrain-mix mixed` to the command. Half the robots train on
the competition route; the other half is split equally across
`G1-Flat-HeightMap`, `RPL-Ascend-Stairs`, `RPL-Descend-Stairs`, `RPL-Ramps`, and
`RPL-Obstacles`. For example, `--num-envs 2000` means 1000 course and 200 on
each expert terrain. The count must be a multiple of ten. These are simultaneous PPO
rollouts of **one shared actor and critic**, not teacher demonstrations. Each
terrain keeps its own command and reward terms; the four RPL terrains also
keep their automatic curricula. There
is no maze expert in this mix. The shared critic uses the same 3679-value
student observation across all six tasks; the actor input and exported student
checkpoint are unchanged.

Begin a mixed run from the five-map BC/DAgger student, such as
`models/RPL/student/dagger/student_v4_2500.pt`. A course-only PPO checkpoint
cannot resume as a mixed PPO run, because the critic input differs. Mixed PPO
checkpoints must resume with `--terrain-mix mixed`, the same robot count, and
the same route-length settings. `Mix/<terrain>/step_reward`,
`Mix/<terrain>/success_rate_step` (or `Mix/flat/fall_rate_step`), and prefixed episode reward terms expose the
separate terrains in TensorBoard/W&B. Compare course success and each isolated
skill against the starting student; equal environment exposure does not imply
equal reward scale or prevent forgetting by itself. The mixed run constructs
six MuJoCo models, so test a small robot count before a long GPU run.

Rehearsal is optional. Its file must be the five-expert DAgger `demos_*.pt`
matching the student. It supplies balanced examples from previously mastered
terrains. Without it, the trainer still uses actor-frozen critic warmup, a
fixed actor normalizer, reduced initial exploration, and conservative PPO
settings; check isolated-terrain retention especially closely. The maze expert
is not used.

The route-length curriculum uses minimum arc lengths to the next waypoint:
2.5 m, 5 m, 8 m, then the remaining one-way route. Each robot advances after
two successful episodes at its current level and drops after three failures.
Twenty percent of episodes revisit the previous level. Starts cover six course
regions and both directions. Heading error grows with the level, eventually
spanning the full circle. The timeout grows with the actual segment length,
capped at 120 seconds. `route_curriculum/*`, `route_success/level_*`, and
`route_success/<region>/<direction>` report progress. Curriculum levels are
saved in every PPO checkpoint and restored when resuming with the same number
of environments.

The first `--critic-warmup` updates keep the actor frozen while fitting the
new critic. Every `model_N.pt` PPO checkpoint has a matching `student_N.pt`
for the existing route evaluator. Continue with:

```bash
python scripts/train_competition_ft.py \
  --resume-ppo logs/rsl_rl/competition_ft/RUN/model_499.pt \
  --num-envs 256 --iterations 200 --segment-lengths 2.5,5,8,full \
  --rehearsal-demos /path/to/demos_2500.pt
```

Keep the environment count and curriculum lengths on resume. Choose
checkpoints by course success and isolated-terrain behaviour, not PPO reward
alone.

## Training behaviour

Training uses the evaluator's look-ahead, speed limits, and filtered forward
speed/yaw feedback as batched GPU tensors. Waypoints determine velocity
commands, segment resets, and curriculum progression; they do not contribute
progress, cross-track, or arrival rewards. There is no time-cost reward.
The policy learns from planar and yaw velocity tracking, a fall penalty, and
the existing orientation, contact, slip, landing, joint, and action-smoothness
terms. The fall weight is -500 before the 0.02-second control-step factor.
The CAD course reserves 2048 constraint rows per world; check GPU memory
before scaling environment count.
