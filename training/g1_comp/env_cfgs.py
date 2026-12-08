"""G1 competition task configs, built on Unitree's G1 rough-terrain task.

Changes from Unitree-G1-Rough:
  - Height scan: 1.6 x 1.0 m at 5 cm (693 points), 0.5 m behind to 1.1 m ahead,
    rays started 2 m above the pelvis, terrain only, clipped (see SCAN_CLIP).
  - Foot clearance reward and critic foot height measured from the ground
    under each foot, not from world z = 0 (which punished being up the stairs).
  - Terrain: competition-height stairs (G1-Comp-Rough) or the course (G1-Comp-Course).
  - Crouch: a "base_height" command (pelvis height above the feet) the robot
    tracks while standing still; posture rewards relax the leg pitch joints while
    crouching (commands.py, mdp.py).
  - Arm override: about 30% of the time the arms follow a smooth random motion
    instead of the policy (as if IK had taken over); the policy is told when
    (actions.py). Posture rewards ignore the arms then.
  - Sim-to-real (each backed by a paper; see training/README.md):
      map noise, delay and blinks on the policy's scan (map_noise.py);
      optional assistive upward force (off by default); mirror augmentation in PPO
      (symmetry.py); 0-30 ms command delay and +/-10% motor gains; a slightly
      stronger torso-wobble penalty; unsafe-stepping penalties (edge, stumble).
Everything else (rewards, randomization, PPO settings) is Unitree's.
"""

from __future__ import annotations

import dataclasses
import math
import os

from mjlab.actuator import DelayedActuatorCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from src.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg, unitree_g1_rough_env_cfg
from src.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg

from . import lanes, mdp, worlds
from .actions import ArmOverrideJointPositionActionCfg
from .commands import BaseHeightCommandCfg
from .map_noise import MapNoiseCfg, noisy_height_scan
from .sensors import (
  FOOT_PATCH_RESOLUTION,
  FOOT_PATCH_SIZE,
  FOOT_SENSOR_NAMES,
  SCAN_RESOLUTION,
  SCAN_SIZE,
  foot_ground_sensor_cfgs,
  grid_shape,
  terrain_scan_cfg,
)
from .terrains import comp_rough_terrains_cfg, course_terrains_cfg

SCAN_NOISE = 0.02  # Original G1-*-HeightMap actor scan noise, in meters.
# The scan reads "pelvis height above the cell". Below -1 m (ground over 1.8 m above
# the feet) means "too tall to ever climb"; above 2 m means "very deep drop".
SCAN_CLIP = (-1.0, 2.0)
FOOT_CLEARANCE_TARGET = 0.12  # m above the ground under the swing foot (Unitree: 0.10)
FOOT_SITES = ("left_foot", "right_foot")
STANDING_SHARE = 0.3  # share of robots told to stand still (Unitree: 0.05); crouching happens here
ARM_OVERRIDE_SHARE = 0.3  # share of time the arms follow random motion instead of the policy
CROUCH_PROB = 0.7  # chance a standing robot is also told to crouch
# Crouch height reward: exp(-(error / std)^2). At 0.05 m the reward was ~0 once the
# robot lagged the command by 10 cm, so a first test learned nothing; 0.15 m gives
# a signal across the whole crouch range.
HEIGHT_TRACKING_STD = 0.15
HEIGHT_TRACKING_WEIGHT = 2.0
# Standing, crouching and arm override ramp in between these training iterations,
# after the policy has learned to walk (env vars let the cluster job change them).
SKILLS_START = int(os.environ.get("G1_COMP_SKILLS_START", 500))
SKILLS_FULL = int(os.environ.get("G1_COMP_SKILLS_FULL", 2000))
# PPO's initial action noise (Unitree: 1.0). With 29 joints and Unitree's action
# smoothness penalty, 1.0 made surviving cost more than falling early in training.
INIT_NOISE_STD = 0.5

# --- Sim-to-real features (papers and pages: training/README.md) ---------------
# What the real SLAM map gets wrong, applied to the policy's scan (map_noise.py):
# +/-2 cm (xy) and +/-3 cm (z) per-episode shift, +/-3 cm per-point noise, 2% missing
# cells, 0-60 ms delay, and a 0.1-0.3 s blink about every 20 s.
MAP_NOISE = MapNoiseCfg()
# Optional upward force carrying this share of the robot's weight while the robots'
# mean terrain level is 0, fading to nothing at ASSIST_CUTOFF_LEVEL (Watch Your Step
# uses 0.5). Training on G1-Comp-Rough only. Off by default: on a 512-robot run the
# robots never left level 0, so it stayed at 50% and they fell without it. Turn it
# on with G1_COMP_ASSIST=0.5 to compare (e.g. on the cluster).
ASSIST_MAX_SHARE = float(os.environ.get("G1_COMP_ASSIST", 0.0))
ASSIST_CUTOFF_LEVEL = 4.0
# Conservative: time from a command to the motors, in 5 ms physics steps (0-30 ms,
# drawn per episode), and a scale on each joint's PD gains (drawn per episode).
COMMAND_DELAY_STEPS = (0, 6)
PD_GAIN_SCALE = (0.9, 1.1)
# Conservative: torso tilt-rate penalty (Unitree: -0.05). The LiDAR is in the head.
TORSO_ANG_VEL_WEIGHT = -0.1
# Unsafe stepping (small, so climbing stairs still pays): a foot on the ground with
# a step edge (> EDGE_HEIGHT between neighbouring points) under its sole, and a foot
# pushed sideways by the ground (a toe hitting a riser). Per foot, per step.
# The edge patch covers exactly the sole, so on 24 cm treads the foot must sit within
# about +/-1.6 cm of the tread centre: EDGE_WEIGHT is kept small so stalling at the
# stairs never pays more than climbing.
EDGE_HEIGHT = 0.05
EDGE_WEIGHT = -0.2
STUMBLE_WEIGHT = -0.3


def _with_command_delay(cfg: ManagerBasedRlEnvCfg) -> None:
  """Wrap the robot's actuators so their position targets arrive late.
  The lag is set per episode by the "command_delay" event."""
  robot = cfg.scene.entities["robot"]
  assert robot.articulation is not None
  actuators = tuple(
    a if isinstance(a, DelayedActuatorCfg) else DelayedActuatorCfg(
      base_cfg=a,
      delay_target="position",
      delay_min_lag=COMMAND_DELAY_STEPS[0],
      delay_max_lag=COMMAND_DELAY_STEPS[1],
      delay_hold_prob=1.0,  # keep the episode's lag (set at reset)
    )
    for a in robot.articulation.actuators
  )
  # replace(): the articulation config is shared with Unitree's own tasks.
  robot.articulation = dataclasses.replace(robot.articulation, actuators=actuators)


def g1_comp_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unitree_g1_rough_env_cfg(play=play)

  # Terrain: competition-height stairs. Same play settings as Unitree's.
  gen = comp_rough_terrains_cfg()
  gen.curriculum = not play
  if play:
    gen.num_rows, gen.num_cols, gen.border_width = 5, 5, 10.0
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_generator = gen
  # Contacts allocated per robot. MuJoCo Warp checks this at startup against one
  # robot at its default spot (x = y = 0), before the first reset. In play that spot
  # is the middle of a random tile (rough ground: ~70 contacts), so play gets 128.
  # Training keeps Unitree's 48: there it is a flat tile corner, and memory grows with
  # it (128 needs ~2 GB more at 1500 robots, which an 8 GB GPU doesn't have).
  if play:
    cfg.sim.nconmax = 128

  # Sensors: our scan replaces Unitree's; add a ground patch under each foot.
  others = tuple(s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan")
  cfg.scene.sensors = (terrain_scan_cfg(), *foot_ground_sensor_cfgs(), *others)

  # Observations: scan in meters, clipped. The policy sees it with SLAM-like errors
  # (off while playing, like Unitree's other observation noise); the critic clean.
  cfg.observations["actor"].terms["height_scan"] = ObservationTermCfg(
    func=noisy_height_scan,
    params={
      "sensor_name": "terrain_scan",
      "grid_shape": grid_shape(SCAN_SIZE, SCAN_RESOLUTION),
      "resolution": SCAN_RESOLUTION,
      "noise": MAP_NOISE,
      "corrupt": not play,
    },
    clip=SCAN_CLIP,
  )
  cfg.observations["critic"].terms["height_scan"] = ObservationTermCfg(
    func=envs_mdp.height_scan, params={"sensor_name": "terrain_scan"}, clip=SCAN_CLIP
  )
  cfg.observations["critic"].terms["foot_height"] = ObservationTermCfg(
    func=mdp.foot_clearance, params={"sensor_names": FOOT_SENSOR_NAMES}
  )
  # Same contact forces as Unitree's, in the robot's heading frame so they can be mirrored.
  cfg.observations["critic"].terms["foot_contact_forces"] = ObservationTermCfg(
    func=mdp.foot_contact_forces_yaw, params={"sensor_name": "feet_ground_contact"}
  )

  # Crouch command (after "twist": it reads the velocity command). It starts off,
  # like the arm override and the extra standing robots: skills_curriculum ramps
  # them in (during play they are on).
  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.rel_standing_envs = STANDING_SHARE if play else 0.05
  cfg.commands["base_height"] = BaseHeightCommandCfg(
    resampling_time_range=(2.0, 5.0), crouch_prob=CROUCH_PROB if play else 0.0
  )

  # Arms sometimes driven by random motion instead of the policy.
  old = cfg.actions["joint_pos"]
  cfg.actions["joint_pos"] = ArmOverrideJointPositionActionCfg(
    entity_name=old.entity_name,
    actuator_names=old.actuator_names,
    scale=old.scale,
    use_default_offset=True,
    preserve_order=old.preserve_order,
    override_prob=ARM_OVERRIDE_SHARE if play else 0.0,
  )
  if not play:
    cfg.curriculum["skills"] = CurriculumTermCfg(
      func=mdp.skills_curriculum,
      params={
        "start_iteration": SKILLS_START,
        "full_iteration": SKILLS_FULL,
        "standing_share": STANDING_SHARE,
        "arm_override_share": ARM_OVERRIDE_SHARE,
        "crouch_prob": CROUCH_PROB,
      },
    )

  # New observations: the commanded height and the arm-override flag (policy and
  # critic), plus the measured height (critic only).
  for group in ("actor", "critic"):
    terms = cfg.observations[group].terms
    terms["height_command"] = ObservationTermCfg(
      func=envs_mdp.generated_commands, params={"command_name": "base_height"}
    )
    terms["arm_override"] = ObservationTermCfg(func=mdp.arm_override_flag)
  cfg.observations["critic"].terms["base_height"] = ObservationTermCfg(func=mdp.measured_base_height)

  # Rewards: track the commanded height; posture terms that allow crouching and
  # ignore overridden arms.
  cfg.rewards["base_height"] = RewardTermCfg(
    func=mdp.base_height_tracking, weight=HEIGHT_TRACKING_WEIGHT, params={"std": HEIGHT_TRACKING_STD}
  )
  cfg.rewards["pose"] = RewardTermCfg(
    func=mdp.crouch_aware_posture,
    weight=cfg.rewards["pose"].weight,
    params={**cfg.rewards["pose"].params, "height_command_name": "base_height"},
  )
  cfg.rewards["stand_still"] = RewardTermCfg(
    func=mdp.crouch_aware_stand_still,
    weight=cfg.rewards["stand_still"].weight,
    params={**cfg.rewards["stand_still"].params, "height_command_name": "base_height"},
  )

  # Reward: swing-foot clearance above the ground under the foot.
  cfg.rewards["foot_clearance"] = RewardTermCfg(
    func=mdp.feet_clearance_terrain,
    weight=cfg.rewards["foot_clearance"].weight,
    params={
      "target_height": FOOT_CLEARANCE_TARGET,
      "sensor_names": FOOT_SENSOR_NAMES,
      "command_name": "twist",
      "command_threshold": 0.1,
      "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITES),
    },
  )

  # Sim-to-real: command delay and motor gains (drawn each episode; training only,
  # like the map noise, so play.py and eval_policy.py show the nominal robot),
  # and a steadier torso.
  if not play:
    _with_command_delay(cfg)
    cfg.events["command_delay"] = EventTermCfg(
      func=dr.sync_actuator_delays, mode="reset", params={"lag_range": COMMAND_DELAY_STEPS}
    )
    cfg.events["pd_gains"] = EventTermCfg(
      func=dr.pd_gains, mode="reset", params={"kp_range": PD_GAIN_SCALE, "kd_range": PD_GAIN_SCALE}
    )
  cfg.rewards["body_ang_vel"].weight = TORSO_ANG_VEL_WEIGHT

  # Unsafe stepping: on a step edge, or hitting a riser.
  cfg.rewards["foot_on_edge"] = RewardTermCfg(
    func=mdp.foot_on_edge,
    weight=EDGE_WEIGHT,
    params={
      "sensor_names": FOOT_SENSOR_NAMES,
      "patch_shape": grid_shape(FOOT_PATCH_SIZE, FOOT_PATCH_RESOLUTION),
      "contact_sensor_name": "feet_ground_contact",
      "edge_height": EDGE_HEIGHT,
    },
  )
  cfg.rewards["foot_stumble"] = RewardTermCfg(
    func=mdp.foot_stumble, weight=STUMBLE_WEIGHT, params={"contact_sensor_name": "feet_ground_contact"}
  )

  # Assistive upward force, only when turned on (it follows the terrain curriculum).
  if not play and ASSIST_MAX_SHARE > 0:
    assist = {"max_fraction": ASSIST_MAX_SHARE, "cutoff_level": ASSIST_CUTOFF_LEVEL}
    cfg.events["assist_force"] = EventTermCfg(func=mdp.assist_force, mode="reset", params=assist)
    cfg.curriculum["assist"] = CurriculumTermCfg(func=mdp.assist_force_log, params=assist)
  return cfg


def g1_comp_course_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """The same robot setup on the competition course, spawning anywhere along it."""
  cfg = g1_comp_rough_env_cfg(play=play)
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_generator = course_terrains_cfg()
  # More contacts per robot: walls, stair side panels, and before the first reset
  # every robot starts in the middle of the ramps.
  cfg.sim.nconmax = 128

  # One copy of the course: no terrain curriculum (so no assist force); spawn on
  # the course's flat spots.
  cfg.curriculum.pop("terrain_levels", None)
  cfg.curriculum.pop("command_vel", None)
  cfg.curriculum.pop("assist", None)
  cfg.events.pop("assist_force", None)
  cfg.events.pop("randomize_terrain", None)
  cfg.events["reset_base"] = EventTermCfg(
    func=envs_mdp.reset_root_state_from_flat_patches,
    mode="reset",
    params={"patch_name": "spawn", "pose_range": {"yaw": (-math.pi, math.pi)}, "velocity_range": {}},
  )

  # Course-sized speeds (the lanes are 2.4 m wide).
  twist = cfg.commands["twist"]
  twist.ranges.lin_vel_x = (-0.5, 1.0)
  twist.ranges.lin_vel_y = (-0.3, 0.3)
  twist.ranges.ang_vel_z = (-1.0, 1.0)
  return cfg


def _flat_ground(cfg: ManagerBasedRlEnvCfg) -> None:
  """A flat floor instead of the terrain grid, with Unitree's flat-ground sim settings.
  The height scan stays (it reads flat ground), so models keep the same inputs."""
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.events.pop("randomize_terrain", None)
  cfg.curriculum.pop("terrain_levels", None)
  cfg.curriculum.pop("assist", None)  # the assist force follows the terrain levels
  cfg.events.pop("assist_force", None)
  cfg.sim.njmax, cfg.sim.nconmax = 300, None
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64


def g1_comp_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Stage 1: learn to walk on flat ground. No crouching or arm override, and
  Unitree's share of standing robots. Same inputs, outputs and sim-to-real
  features as G1-Comp-Rough, so its model fine-tunes there (train.py --from)."""
  cfg = g1_comp_rough_env_cfg(play=play)
  _flat_ground(cfg)
  cfg.curriculum.pop("skills", None)
  cfg.commands["twist"].rel_standing_envs = 0.05
  cfg.commands["base_height"].crouch_prob = 0.0
  cfg.actions["joint_pos"].override_prob = 0.0
  return cfg


def g1_comp_crouch_test_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Quick check of crouching and arm override on a small GPU: flat ground, most
  robots standing, both skills on from the start. Same observations and actions
  as the other tasks, so its checkpoints play on them too."""
  cfg = g1_comp_rough_env_cfg(play=True)  # play=True: skills on, no curriculum
  if not play:  # undo the play-only settings that matter for training
    rough = g1_comp_rough_env_cfg(play=False)
    cfg.episode_length_s = rough.episode_length_s
    cfg.observations["actor"].enable_corruption = True
    cfg.observations["actor"].terms["height_scan"].params["corrupt"] = True
    cfg.events["push_robot"] = rough.events["push_robot"]
    _with_command_delay(cfg)
    cfg.events["command_delay"] = rough.events["command_delay"]
    cfg.events["pd_gains"] = rough.events["pd_gains"]
  _flat_ground(cfg)
  cfg.curriculum = {}
  cfg.commands["twist"].rel_standing_envs = 0.6
  cfg.commands["base_height"].crouch_prob = 0.8
  return cfg


def g1_comp_ppo_runner_cfg(experiment_name: str) -> RslRlOnPolicyRunnerCfg:
  cfg = unitree_g1_ppo_runner_cfg()
  cfg.experiment_name = experiment_name
  cfg.actor.distribution_cfg["init_std"] = INIT_NOISE_STD
  # RSL-RL's PPO with mirror augmentation (symmetry.py). Same networks and files.
  cfg.algorithm.class_name = "g1_comp.symmetry:MirrorPPO"
  return cfg


# Existing height-map policy family from main. Keep its observations and runner
# settings separate from the newer Flat/Open/Competition task family.

def g1_flat_heightmap_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Unitree's flat walking task with a flattened 693-point terrain scan.

  Appends the scan to each group's original vector: 791 actor observations and
  806 critic observations. All other flat-ground settings are inherited.
  """
  cfg = unitree_g1_flat_env_cfg(play=play)
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (terrain_scan_cfg(),)

  for group, noise in (("actor", Unoise(n_min=-SCAN_NOISE, n_max=SCAN_NOISE)), ("critic", None)):
    cfg.observations[group].terms["height_scan"] = ObservationTermCfg(
      func=envs_mdp.height_scan,
      params={"sensor_name": "terrain_scan"},
      noise=noise,
      clip=SCAN_CLIP,
    )
  return cfg



def g1_rough_heightmap_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Rough terrain for continuing a G1-Flat-HeightMap walking checkpoint.

  Keeps all observation columns and the original joint actions. Critic foot
  heights and the clearance reward use local ground rather than world z.
  """
  cfg = g1_flat_heightmap_env_cfg(play=play)
  rough = unitree_g1_rough_env_cfg(play=play)
  cfg.scene.terrain = rough.scene.terrain
  cfg.sim = rough.sim
  cfg.events = rough.events
  cfg.curriculum = rough.curriculum
  cfg.sim.nconmax = 128

  # Preserve the terrain range used by the existing height-map checkpoints.
  gen = comp_rough_terrains_cfg(stair_height_range=(0.05, 0.23))
  gen.curriculum = not play
  if play:
    gen.num_rows, gen.num_cols, gen.border_width = 5, 5, 10.0
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_generator = gen
  # Start transfer runs on the easiest row; terrain_levels promotes successes.
  cfg.scene.terrain.max_init_terrain_level = 0
  cfg.scene.sensors = (cfg.scene.sensors or ()) + foot_ground_sensor_cfgs()
  cfg.observations["critic"].terms["foot_height"] = ObservationTermCfg(
    func=mdp.foot_clearance, params={"sensor_names": FOOT_SENSOR_NAMES}
  )
  clearance = cfg.rewards["foot_clearance"]
  clearance.func = mdp.feet_clearance_terrain
  clearance.params = {**clearance.params, "sensor_names": FOOT_SENSOR_NAMES}
  cfg.rewards["track_linear_velocity"].weight = 5.0
  cfg.rewards["track_angular_velocity"].weight = 5.0
  return cfg



def g1_course_heightmap_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Deterministic course evaluation for G1-Rough-HeightMap checkpoints.

  Keep the rough policy's observations and actions exactly as trained. The
  course origin is the CAD start at (11.0, 4.21), so a zero-offset root reset
  begins in the start area facing toward decreasing CAD x.
  """
  cfg = g1_rough_heightmap_env_cfg(play=True)
  assert cfg.scene.terrain is not None
  cfg.scene.num_envs = 1
  cfg.scene.terrain.terrain_generator = course_terrains_cfg()
  cfg.sim.nconmax = 512  # one robot on the CAD course; observed contact demand exceeds 200
  cfg.seed = 42
  cfg.curriculum = {}
  for event in ("randomize_terrain", "foot_friction", "encoder_bias", "base_com"):
    cfg.events.pop(event, None)
  cfg.events["reset_base"] = EventTermCfg(
    func=envs_mdp.reset_root_state_uniform,
    mode="reset",
    params={"pose_range": {"yaw": (math.pi, math.pi)}, "velocity_range": {}},
  )
  twist = cfg.commands["twist"]
  twist.ranges.lin_vel_x = (-0.5, 1.0)
  twist.ranges.lin_vel_y = (-0.3, 0.3)
  twist.ranges.ang_vel_z = (-1.0, 1.0)
  return cfg



def g1_flat_heightmap_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Original Unitree flat MLP/PPO settings, with a separate log directory."""
  cfg = unitree_g1_ppo_runner_cfg()
  cfg.experiment_name = "g1_flat_heightmap"
  return cfg



def g1_rough_heightmap_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = g1_flat_heightmap_ppo_runner_cfg()
  cfg.experiment_name = "g1_rough_heightmap"
  return cfg



def g1_course_heightmap_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = g1_rough_heightmap_ppo_runner_cfg()
  cfg.experiment_name = "g1_course_heightmap"
  return cfg


# A trip can pitch the torso well past the flat task's 70 degree cutoff and
# still be stood up from. Past this the robot is on its side.
BLIND_FALL_ANGLE = math.radians(110.0)
# Recovery bonus starts once the torso is this far off vertical.
BLIND_RECOVERY_TILT = math.radians(25.0)
BLIND_RECOVERY_WEIGHT = 5.0


def g1_blind_recover_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Fine-tune the blind flat walker (Unitree-G1-Flat, 98 actor inputs).

  Robots are split in thirds across flat, ramp, and obstacle columns, the same
  way student DAgger splits environments across experts. Each column has its own
  curriculum row and its own TensorBoard curves. The actor and critic stay the
  flat policy's: no height scan. The fall limit is wider than the flat task's,
  and `upright_recovery` pays for standing back up after a tilt.
  """
  cfg = unitree_g1_flat_env_cfg(play=play)
  # Set by scripts/play.py before this module is imported.
  column = os.environ.get("G1_PLAY_COLUMN", "")
  on_course = play and os.environ.get("G1_PLAY_COURSE") == "1"
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "generator"
  cfg.scene.terrain.max_init_terrain_level = 0
  cfg.sim.njmax = 800
  if on_course:
    cfg.scene.terrain.terrain_generator = course_terrains_cfg()
    cfg.sim.nconmax = 512
    # One robot against the course boxes. Contacts plus joint limits peaked near 1200.
    cfg.sim.njmax = 2048
    # The flat task caps contact-sensor matches at 64. The course's boxes exceed
    # that (observed about 195), and the overflow segfaults the viewer.
    cfg.sim.contact_sensor_maxmatch = 512
  else:
    world = worlds.ramp_obstacle_world_cfg()
    # One terrain type per column. The row curriculum is a separate term, training only.
    world.curriculum = True
    if play and not column:
      world.num_rows = 4
    cfg.scene.terrain.terrain_generator = world
    cfg.sim.nconmax = 256

  old = cfg.commands["twist"]
  assert isinstance(old, UniformVelocityCommandCfg)
  cfg.commands["twist"] = lanes.LaneVelocityCommandCfg(
    **{f.name: getattr(old, f.name) for f in dataclasses.fields(old)},
    lane_prob=0.9,
    heading_jitter=0.25,
  )
  twist = cfg.commands["twist"]
  twist.rel_heading_envs = 0.9
  twist.ranges = UniformVelocityCommandCfg.Ranges(
    heading=(-math.pi, math.pi), lin_vel_x=(-0.2, 0.8), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-1.0, 1.0)
  )
  cfg.curriculum.pop("command_vel", None)
  cfg.terminations["fell_over"].params["limit_angle"] = BLIND_FALL_ANGLE
  cfg.rewards["upright_recovery"] = RewardTermCfg(
    func=mdp.upright_recovery, weight=BLIND_RECOVERY_WEIGHT, params={"min_tilt": BLIND_RECOVERY_TILT}
  )

  if on_course:
    # Course origin is the CAD start. Face -x, toward the door.
    spawn = EventTermCfg(
      func=envs_mdp.reset_root_state_uniform,
      mode="reset",
      params={"pose_range": {"yaw": (math.pi, math.pi)}, "velocity_range": {}},
    )
  else:
    spawn = EventTermCfg(
      func=envs_mdp.reset_root_state_from_flat_patches,
      mode="reset",
      params={"patch_name": "spawn", "pose_range": {"yaw": (-math.pi, math.pi)}, "velocity_range": {}},
    )
  events = dict(cfg.events)
  if on_course:
    events.pop("randomize_terrain", None)
    first = {}
  elif play and column:
    events.pop("randomize_terrain", None)
    first = {
      "pin_column": EventTermCfg(
        func=lanes.pin_blind_column, mode="reset", params={"name": column}
      )
    }
  else:
    first = {k: events.pop(k) for k in ("randomize_terrain",) if k in events}
  events.pop("reset_base", None)
  cfg.events = {**first, "reset_base": spawn, **events, "mark_start": EventTermCfg(
    func=lanes.mark_start, mode="reset"
  )}
  if not play:
    cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
      func=lanes.split_terrain_levels, params={"command_name": "twist"}
    )
    cfg.events["require_split"] = EventTermCfg(
      func=lanes.require_blind_split, mode="startup"
    )
    # scripts/train.py sets this before the task is imported. The row is only the
    # starting point; later resets still promote and demote.
    if (selected := os.environ.get("G1_TRAIN_START_LEVEL")) is not None:
      level = int(selected)
      rows = cfg.scene.terrain.terrain_generator.num_rows
      if not 0 <= level < rows:
        raise ValueError(f"G1_TRAIN_START_LEVEL must be 0–{rows - 1}")
      cfg.events["start_terrain_level"] = EventTermCfg(
        func=lanes.set_initial_terrain_level, mode="startup", params={"level": level}
      )
  return cfg


def g1_blind_recover_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Unitree's PPO, with a lower step size so the flat gait survives the fine-tune."""
  cfg = unitree_g1_ppo_runner_cfg()
  cfg.experiment_name = "g1_blind_recover"
  cfg.algorithm.learning_rate = 3.0e-4
  cfg.max_iterations = 2000
  return cfg
