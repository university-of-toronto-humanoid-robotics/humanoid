"""Our G1 tasks for the IEEE Humanoids 2026 Loco-Manipulation Challenge.

Importing this package registers:
  G1-Flat-HeightMap  original flat walking with a flattened height map
  G1-CNN-Flat-HeightMap  the same flat task with a CNN height-map actor
  G1-Rough-HeightMap  compatible rough terrain for the flat checkpoint
  G1-Open-HeightMap   Open lanes with that same checkpoint layout
  G1-Open-Noisy-HeightMap  same Open task, student-style noisy actor map and clean critic map
  G1-Open-Maze-HeightMap  winding lanes, ramps and beams with wall clearance
  G1-Course-HeightMap  competition course for that checkpoint
  G1-Comp-Flat    stage 1: walking only, on flat ground (fine-tune it on G1-Comp-Rough)
  G1-Comp-Rough   height-aware walking on rough terrain with competition-height stairs
  G1-Comp-Course  the same policy setup on the competition course (sim/competition/)
  G1-Comp-Crouch-Test  quick check of crouching + arm override on flat ground (small GPUs)
  RPL-CNN-Ascend-Stairs  RPL-inspired stair rewards with a CNN height-map actor
  RPL-Maze  flat corridors and narrow doorways with RPL foot safety rewards
  RPL-Descend-Slower  descent with lighter stumble and stronger tread-contact rewards

Flat, Ramp, Stairs, Open, Rough, VeryRough, Competition and their -Crouch
variants share the new policy layout. G1-Flat-HeightMap, G1-Rough-HeightMap,
G1-Open-HeightMap, G1-Open-Maze-HeightMap, and G1-Course-HeightMap share the older height-map layout. G1-Comp-* is a
third layout. Checkpoints from different families are not interchangeable.
Needs Unitree's code on the path (training/unitree_rl_mjlab); the scripts in
training/scripts/ set that up.
"""

from mjlab.tasks.registry import register_mjlab_task
from mjlab.rl import MjlabOnPolicyRunner
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  g1_course_heightmap_env_cfg,
  g1_course_heightmap_ppo_runner_cfg,
  g1_comp_course_env_cfg,
  g1_comp_crouch_test_env_cfg,
  g1_comp_flat_env_cfg,
  g1_comp_ppo_runner_cfg,
  g1_comp_rough_env_cfg,
  g1_flat_corrupted_heightmap_env_cfg,
  g1_flat_heightmap_env_cfg,
  g1_flat_heightmap_ppo_runner_cfg,
  g1_rough_heightmap_env_cfg,
  g1_rough_heightmap_ppo_runner_cfg,
)
from .tasks import (TASKS, open_heightmap_env_cfg, open_heightmap_ppo_runner_cfg,
                    open_noisy_heightmap_env_cfg, open_noisy_heightmap_ppo_runner_cfg,
                    open_maze_heightmap_env_cfg, open_maze_heightmap_ppo_runner_cfg, runner_cfg)
from .rpl import (RPL_TASKS, rpl_descend_slower_env_cfg, rpl_env_cfg,
                  rpl_maze_env_cfg, rpl_runner_cfg)
from .rpl_cnn import TASK as RPL_CNN_ASCEND_TASK, cnn_ascend_env_cfg, cnn_ascend_runner_cfg
from .cnn_flat import TASK as CNN_FLAT_TASK, cnn_flat_runner_cfg
from .course_ft import TASK as COURSE_FT_TASK, course_ft_env_cfg, course_ft_runner_cfg
from .course_ppo import CourseRunner

register_mjlab_task(
  task_id="G1-Flat-HeightMap",
  env_cfg=g1_flat_heightmap_env_cfg(),
  play_env_cfg=g1_flat_heightmap_env_cfg(play=True),
  rl_cfg=g1_flat_heightmap_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="G1-Flat-Corrupted-HeightMap",
  env_cfg=g1_flat_corrupted_heightmap_env_cfg(),
  play_env_cfg=g1_flat_corrupted_heightmap_env_cfg(play=True),
  rl_cfg=g1_flat_heightmap_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id=CNN_FLAT_TASK,
  env_cfg=g1_flat_heightmap_env_cfg(),
  play_env_cfg=g1_flat_heightmap_env_cfg(play=True),
  rl_cfg=cnn_flat_runner_cfg(),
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
  task_id="G1-Open-Noisy-HeightMap",
  env_cfg=open_noisy_heightmap_env_cfg(),
  play_env_cfg=open_noisy_heightmap_env_cfg(play=True),
  rl_cfg=open_noisy_heightmap_ppo_runner_cfg(),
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
  task_id="G1-Course-HeightMap",
  env_cfg=g1_course_heightmap_env_cfg(),
  play_env_cfg=g1_course_heightmap_env_cfg(play=True),
  rl_cfg=g1_course_heightmap_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id=COURSE_FT_TASK,
  env_cfg=course_ft_env_cfg(),
  play_env_cfg=course_ft_env_cfg(play=True),
  rl_cfg=course_ft_runner_cfg(),
  runner_cls=CourseRunner,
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

for _task_id, _feature in RPL_TASKS.items():
  register_mjlab_task(
    task_id=_task_id,
    env_cfg=rpl_env_cfg(_feature),
    play_env_cfg=rpl_env_cfg(_feature, play=True),
    rl_cfg=rpl_runner_cfg(_task_id),
    runner_cls=VelocityOnPolicyRunner,
  )

register_mjlab_task(
  task_id="RPL-Maze",
  env_cfg=rpl_maze_env_cfg(),
  play_env_cfg=rpl_maze_env_cfg(play=True),
  rl_cfg=rpl_runner_cfg("RPL-Maze"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="RPL-Descend-Slower",
  env_cfg=rpl_descend_slower_env_cfg(),
  play_env_cfg=rpl_descend_slower_env_cfg(play=True),
  rl_cfg=rpl_runner_cfg("RPL-Descend-Slower"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id=RPL_CNN_ASCEND_TASK,
  env_cfg=cnn_ascend_env_cfg(),
  play_env_cfg=cnn_ascend_env_cfg(play=True),
  rl_cfg=cnn_ascend_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
