"""Our G1 tasks for the IEEE Humanoids 2026 Loco-Manipulation Challenge.

Importing this package registers:
  G1-Flat-HeightMap  original flat walking with a flattened height map
  G1-Rough-HeightMap  compatible rough terrain for the flat checkpoint
  G1-Open-HeightMap   Open lanes with that same checkpoint layout
  G1-Open-Maze-HeightMap  winding lanes, ramps and beams with wall clearance
  G1-Open-HeightMap-v2   Open lanes with the v2 rewards (look-ahead, posture, steadier torso)
  G1-Open-Maze-HeightMap-v2  the maze with the v2 rewards
  G1-Open-Noisy-HeightMap-v3, G1-Open-Maze-Noisy-HeightMap-v3  the v2 tasks with the
                  noisy student elevation map as the actor's scan, softer hip pose and wall contact
  G1-Mixed-Noisy-HeightMap-v3  the same, on Open's lanes and the maze in one world
  G1-Course-HeightMap  competition course for that checkpoint
  G1-Blind-Recover  Unitree-G1-Flat layout, robots split across flat, ramps, and obstacles,
                  with a wider fall limit and a reward for standing back up. Fine-tune models/g1_walk.
  G1-Comp-Flat    stage 1: walking only, on flat ground (fine-tune it on G1-Comp-Rough)
  G1-Comp-Rough   height-aware walking on rough terrain with competition-height stairs
  G1-Comp-Course  the same policy setup on the competition course (sim/competition/)
  G1-Comp-Crouch-Test  quick check of crouching + arm override on flat ground (small GPUs)

Flat, Ramp, Stairs, Open, Rough, VeryRough, Competition and their -Crouch
variants share the new policy layout. G1-Flat-HeightMap, G1-Rough-HeightMap,
G1-Open-HeightMap(-v2), G1-Open-Maze-HeightMap(-v2), the -Noisy-HeightMap-v3 tasks, and G1-Course-HeightMap share the older height-map layout. G1-Comp-* is a
third layout. Checkpoints from different families are not interchangeable.
Needs Unitree's code on the path (training/unitree_rl_mjlab); the scripts in
training/scripts/ set that up.
"""

from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  g1_blind_recover_env_cfg,
  g1_blind_recover_ppo_runner_cfg,
  g1_course_heightmap_env_cfg,
  g1_course_heightmap_ppo_runner_cfg,
  g1_comp_course_env_cfg,
  g1_comp_crouch_test_env_cfg,
  g1_comp_flat_env_cfg,
  g1_comp_ppo_runner_cfg,
  g1_comp_rough_env_cfg,
  g1_flat_heightmap_env_cfg,
  g1_flat_heightmap_ppo_runner_cfg,
  g1_rough_heightmap_env_cfg,
  g1_rough_heightmap_ppo_runner_cfg,
)
from .tasks import (TASKS, mixed_noisy_heightmap_v3_env_cfg, noisy_heightmap_v3_ppo_runner_cfg,
                    open_maze_noisy_heightmap_v3_env_cfg, open_noisy_heightmap_v3_env_cfg,
                    open_heightmap_env_cfg, open_heightmap_ppo_runner_cfg,
                    open_heightmap_v2_env_cfg, open_heightmap_v2_ppo_runner_cfg,
                    open_maze_heightmap_env_cfg, open_maze_heightmap_ppo_runner_cfg,
                    open_maze_heightmap_v2_env_cfg, open_maze_heightmap_v2_ppo_runner_cfg, runner_cfg)

register_mjlab_task(
  task_id="G1-Flat-HeightMap",
  env_cfg=g1_flat_heightmap_env_cfg(),
  play_env_cfg=g1_flat_heightmap_env_cfg(play=True),
  rl_cfg=g1_flat_heightmap_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="G1-Rough-HeightMap",
  env_cfg=g1_rough_heightmap_env_cfg(),
  play_env_cfg=g1_rough_heightmap_env_cfg(play=True),
  rl_cfg=g1_rough_heightmap_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="G1-Open-HeightMap",
  env_cfg=open_heightmap_env_cfg(),
  play_env_cfg=open_heightmap_env_cfg(play=True),
  rl_cfg=open_heightmap_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="G1-Open-HeightMap-v2",
  env_cfg=open_heightmap_v2_env_cfg(),
  play_env_cfg=open_heightmap_v2_env_cfg(play=True),
  rl_cfg=open_heightmap_v2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="G1-Open-Maze-HeightMap",
  env_cfg=open_maze_heightmap_env_cfg(),
  play_env_cfg=open_maze_heightmap_env_cfg(play=True),
  rl_cfg=open_maze_heightmap_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="G1-Open-Maze-HeightMap-v2",
  env_cfg=open_maze_heightmap_v2_env_cfg(),
  play_env_cfg=open_maze_heightmap_v2_env_cfg(play=True),
  rl_cfg=open_maze_heightmap_v2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

for _task_id, _make in {
  "G1-Open-Noisy-HeightMap-v3": open_noisy_heightmap_v3_env_cfg,
  "G1-Open-Maze-Noisy-HeightMap-v3": open_maze_noisy_heightmap_v3_env_cfg,
  "G1-Mixed-Noisy-HeightMap-v3": mixed_noisy_heightmap_v3_env_cfg,
}.items():
  register_mjlab_task(
    task_id=_task_id,
    env_cfg=_make(),
    play_env_cfg=_make(play=True),
    rl_cfg=noisy_heightmap_v3_ppo_runner_cfg(_task_id.lower().replace("-", "_")),
    runner_cls=VelocityOnPolicyRunner,
  )

register_mjlab_task(
  task_id="G1-Blind-Recover",
  env_cfg=g1_blind_recover_env_cfg(),
  play_env_cfg=g1_blind_recover_env_cfg(play=True),
  rl_cfg=g1_blind_recover_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="G1-Course-HeightMap",
  env_cfg=g1_course_heightmap_env_cfg(),
  play_env_cfg=g1_course_heightmap_env_cfg(play=True),
  rl_cfg=g1_course_heightmap_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="G1-Comp-Flat",
  env_cfg=g1_comp_flat_env_cfg(),
  play_env_cfg=g1_comp_flat_env_cfg(play=True),
  rl_cfg=g1_comp_ppo_runner_cfg("g1_comp_flat"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="G1-Comp-Rough",
  env_cfg=g1_comp_rough_env_cfg(),
  play_env_cfg=g1_comp_rough_env_cfg(play=True),
  rl_cfg=g1_comp_ppo_runner_cfg("g1_comp_rough"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="G1-Comp-Course",
  env_cfg=g1_comp_course_env_cfg(),
  play_env_cfg=g1_comp_course_env_cfg(play=True),
  rl_cfg=g1_comp_ppo_runner_cfg("g1_comp_course"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="G1-Comp-Crouch-Test",
  env_cfg=g1_comp_crouch_test_env_cfg(),
  play_env_cfg=g1_comp_crouch_test_env_cfg(play=True),
  rl_cfg=g1_comp_ppo_runner_cfg("g1_comp_crouch_test"),
  runner_cls=VelocityOnPolicyRunner,
)

# The new tasks (tasks.py): Flat, Ramp, Stairs, Open, Rough, VeryRough, Competition,
# and each again as <Task>-Crouch.
for _task_id, _make in TASKS.items():
  register_mjlab_task(
    task_id=_task_id,
    env_cfg=_make(),
    play_env_cfg=_make(play=True),
    rl_cfg=runner_cfg(_task_id),
    runner_cls=VelocityOnPolicyRunner,
  )
