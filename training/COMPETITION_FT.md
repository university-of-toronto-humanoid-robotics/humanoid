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
speed/yaw feedback as batched GPU tensors. Successful arrival earns the
arrival bonus without the inherited generic termination penalty; only a fall
gets the fall penalty. The time cost is small (-0.05 per second after
control-step scaling) so finishing a segment remains worthwhile. The fall term
is -500 before the 0.02-second control-step factor. Route progress is signed
arc-length progress. Existing
orientation, contact, slip, landing, joint, and action-smoothness terms remain.
Rewards scale by the 0.02-second control step. The CAD course reserves 2048
constraint rows per world; check GPU memory before scaling environment count.
