"""The G1 tasks, one per world. Train on one, fine-tune on another: every task
here has the same inputs and outputs, so any model runs (and continues) on any task.

  Flat         flat ground. The base model: learn to walk and follow commands.
  Ramp         lanes of the course's 15 degree ramp tiles.
  Stairs       narrow lanes of the course's stairs, up to a landing and down.
  Open         all the course's parts (ramps, stairs, beams, door sill) in random
               order, in endless lanes. The generalist: one model for everything.
  Rough        realistic rough ground (bumps, gentle slopes, curbs).
  VeryRough    much rougher than expected, for robustness.
  Competition  the competition course itself, from the organizers' CAD.

  <Task>-Crouch  the same world, plus crouching: more robots stand still, and most
               of those are told to lower the pelvis (down to 0.42 m).

What a robot is doing at any moment (the "division"; constants below):
  - walking a commanded velocity: 90% (75% in -Crouch tasks). In lanes most are
    told to walk along the lane; on open ground in any direction.
  - standing still: 10% (25% in -Crouch tasks, 60% of those crouching).
  - arms moved by someone else (random motion, as the IK will do): half of the
    standing time and 5% of the walking time.

Built on Unitree's G1 rough task (robot, motors, most rewards, randomization), with
the height map, sim-to-real noise and rewards of our older G1-Comp-* tasks
(env_cfgs.py), minus what broke those: no fixed-schedule "skills ramp", far fewer
standing robots, and the arm takeover is rare while walking.
"""

from __future__ import annotations

import dataclasses
import math
import os
from collections.abc import Callable
from functools import partial

from mjlab.actuator import DelayedActuatorCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.terrains import TerrainGeneratorCfg
from src.assets.robots.unitree_g1.g1_constants import FULL_COLLISION
from src.tasks.velocity.config.g1.env_cfgs import unitree_g1_rough_env_cfg
from src.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg

from . import lanes, mdp, worlds
from .actions import ArmOverrideJointPositionActionCfg
from .camera import fpv_enabled, head_camera_cfg
from .commands import BaseHeightCommandCfg
from .env_cfgs import g1_rough_heightmap_env_cfg, g1_rough_heightmap_ppo_runner_cfg
from .map_noise import MapNoiseCfg
from .scan import terrain_heights, terrain_heights_clean
from .sensors import (
  BEAM_AHEAD_SENSOR_NAMES,
  BEAM_SENSOR_NAMES,
  FOOT_PATCH_RESOLUTION,
  FOOT_PATCH_SIZE,
  FOOT_SENSOR_NAMES,
  SCAN_RESOLUTION,
  SCAN_SIZE,
  STEP_AHEAD_SENSOR_NAMES,
  STEP_AHEAD_SIZE,
  foot_ground_sensor_cfgs,
  foot_beam_ahead_sensor_cfgs,
  foot_beam_sensor_cfgs,
  foot_step_ahead_sensor_cfgs,
  grid_shape,
  terrain_scan_cfg,
)
from .terrains import course_terrains_cfg

# --- What the robots are told to do ---------------------------------------------
STANDING_SHARE = 0.10  # robots told to stand still (Unitree: 0.05)
CROUCH_STANDING_SHARE = 0.25  # the same, in -Crouch tasks
CROUCH_PROB = 0.6  # -Crouch tasks: chance a standing robot is also told to crouch
ARM_SHARE_WALKING = 0.05  # share of walking time the arms follow random motion
ARM_SHARE_STANDING = 0.5  # share of standing time (that is when the IK presses buttons)
YAW_RATE_SHARE = 0.3  # robots given a fixed turning rate (a joystick) instead of a heading to face
# Speeds (m/s, rad/s). Open ground: any direction. Lanes: mostly forward along the lane.
OPEN_SPEEDS = dict(lin_vel_x=(-0.5, 1.0), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-1.0, 1.0))
LANE_SPEEDS = dict(lin_vel_x=(-0.2, 0.8), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-1.0, 1.0))
LANE_SHARE = 0.9  # lanes: share of robots told to walk along the lane (the rest: any heading)
START_LEVEL = 1  # hardest terrain row a robot may start on (rows 0-9); they earn the rest
OPEN_HEIGHTMAP_ARM_POSE_WEIGHT = -0.5  # keep shoulders and elbows near their default pose
# v2 tasks: with a beam just ahead, the swing foot's clearance
# target becomes this far above the beam top (sole height, from the foot site).
BEAM_LOOKAHEAD_MARGIN = 0.08
HIP_POSE_WEIGHT = -0.5  # v2: keep hip yaw and roll near their default pose
STEP_LOOKAHEAD_MARGIN = 0.08  # v2: swing-foot target this far above a step up ahead
V2_ORIENTATION_WEIGHT = -5.0  # v2: torso tilt penalty (Unitree: -1)
# v2: beam_lift, the sole's lowest point short of 8 cm over a beam (m) x foot speed (m/s).
# Under model_16699 it is -0.43/s on level-8 beam lanes (~10% of linear tracking
# there) and -0.02/s averaged over the training world; it falls to 0 as the feet clear.
V2_BEAM_LIFT_WEIGHT = -40.0
# v2: per foot standing on a step edge (G1-Comp tasks: -0.2). Under model_16699, 8%
# of planted-foot time on level-8 stairs is on an edge; at -1 that is -0.11/s there
# and -0.13/s over the training world (edges by beams and sills count too), about
# the size of the arm pose and torso tilt terms.
V2_EDGE_WEIGHT = 0.0 #-1.0 - seems to prioritize standing before stairs for foot placement on flat ground
V2_TRACKING_STD = 0.35  # v2: velocity tracking width, m/s (Unitree: 0.5); standing at 0.4 m/s pays 27%, not 53%
# Open-HeightMap-v2: lane columns of each kind, of 11 (Open: 6 mixed, 3 stairs, 2 ramps).
V2_OPEN_LANE_COLUMNS = {"mixed": 4, "stairs": 5, "ramps": 2}
# Open-HeightMap-v2: share of big heading changes (> 37 deg) met by turning on the spot,
# then walking, as the course route follower does (also its yaw gain). About a fifth
# of lane commands start with such a change: ~2 s turns, ~6% of the time.
V2_TURN_IN_PLACE_PROB = 0.5

# --- Height map and rewards (as in the G1-Comp-* tasks; see training/README.md) ----
# The height map reads terrain height relative to the feet (scan.py): 0 on flat
# ground. Clipped at 0.9 m: taller is a wall, deeper is a drop, whatever the number.
SCAN_CLIP = (-0.9, 0.9)
FOOT_CLEARANCE_TARGET = 0.12  # m above the ground under the swing foot (Unitree: 0.10)
FOOT_SITES = ("left_foot", "right_foot")
HEIGHT_TRACKING_STD = 0.15
HEIGHT_TRACKING_WEIGHT = 2.0
TORSO_ANG_VEL_WEIGHT = -0.1  # Unitree: -0.05. The LiDAR is in the head.
EDGE_HEIGHT = 0.05  # m between neighbouring points under a sole that counts as a step edge
EDGE_WEIGHT = -0.2
STUMBLE_WEIGHT = -0.3
ARM_IDLE_WEIGHT = -0.01  # keeps the policy's arm outputs near zero while the arms are overridden
INIT_NOISE_STD = 0.5  # PPO's starting action noise (Unitree: 1.0)

# --- Contacts ----------------------------------------------------------------------
# Unitree lets all 33 collision shapes of the robot touch everything. Every pair of
# (robot shape, terrain shape) costs time each step, and a world has thousands of
# terrain shapes. Only the legs should ever touch the world, so the feet, shins,
# ankle braces and thighs (20 shapes) keep full contact, and the pelvis, hips, torso,
# head, arms and hands (13 shapes) only collide with the robot itself (arms still
# can't pass through the body). G1_FULL_CONTACT=1 gives Unitree's contacts back.
LEGS_ONLY_WORLD_CONTACT = os.environ.get("G1_FULL_CONTACT", "0") != "1"
_LEG_GEOMS = r"^(left|right)_(foot[1-7]|shin|linkage_brace|thigh)_collision$"
_WORLD, _SELF = 1, 2  # contact bits: terrain is on bit 1 (MuJoCo's default)

# --- Sim-to-real (training only; play shows the nominal robot) ---------------------
MAP_NOISE = MapNoiseCfg()  # what a SLAM map gets wrong (map_noise.py)
COMMAND_DELAY_STEPS = (0, 6)  # joint commands arrive 0-30 ms late (5 ms steps), per episode
PD_GAIN_SCALE = (0.9, 1.1)  # each joint's motor gains, per episode


def _delay_commands(cfg: ManagerBasedRlEnvCfg) -> None:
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
  cfg.events["command_delay"] = EventTermCfg(
    func=dr.sync_actuator_delays, mode="reset", params={"lag_range": COMMAND_DELAY_STEPS}
  )


def _base_cfg(play: bool, crouch: bool) -> ManagerBasedRlEnvCfg:
  """The robot, its inputs, commands and rewards. The world is added by each task."""
  cfg = unitree_g1_rough_env_cfg(play=play)

  if LEGS_ONLY_WORLD_CONTACT:
    bits = {_LEG_GEOMS: _WORLD | _SELF, ".*_collision": _SELF}
    cfg.scene.entities["robot"].collisions = (
      dataclasses.replace(FULL_COLLISION, contype=dict(bits), conaffinity=dict(bits)),
    )

  # Sensors: our height scan replaces Unitree's; a ground patch under each foot.
  others = tuple(s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan")
  cfg.scene.sensors = (terrain_scan_cfg(), *foot_ground_sensor_cfgs(), *others)
  # First-person view (play.py --fpv / --ros): the head camera. Never while training.
  if play and fpv_enabled():
    cfg.scene.sensors += (head_camera_cfg(),)

  # Inputs. The policy's scan has SLAM-like errors while training; the critic's is clean.
  actor, critic = cfg.observations["actor"].terms, cfg.observations["critic"].terms
  actor["height_scan"] = ObservationTermCfg(
    func=terrain_heights,
    params={
      "sensor_name": "terrain_scan",
      "grid_shape": grid_shape(SCAN_SIZE, SCAN_RESOLUTION),
      "resolution": SCAN_RESOLUTION,
      "noise": MAP_NOISE,
      "corrupt": not play,
    },
    clip=SCAN_CLIP,
  )
  critic["height_scan"] = ObservationTermCfg(
    func=terrain_heights_clean, params={"sensor_name": "terrain_scan"}, clip=SCAN_CLIP
  )
  critic["foot_height"] = ObservationTermCfg(func=mdp.foot_clearance, params={"sensor_names": FOOT_SENSOR_NAMES})
  critic["foot_contact_forces"] = ObservationTermCfg(
    func=mdp.foot_contact_forces_yaw, params={"sensor_name": "feet_ground_contact"}
  )
  for terms in (actor, critic):
    terms["height_command"] = ObservationTermCfg(
      func=envs_mdp.generated_commands, params={"command_name": "base_height"}
    )
    terms["arm_override"] = ObservationTermCfg(func=mdp.arm_override_flag)
  critic["base_height"] = ObservationTermCfg(func=mdp.measured_base_height)

  # Commands: velocity (speeds fixed: no widening to 2 m/s later), then the crouch
  # height (after "twist": it reads the velocity command).
  old = cfg.commands["twist"]
  assert isinstance(old, UniformVelocityCommandCfg)
  cfg.commands["twist"] = lanes.LaneVelocityCommandCfg(
    entity_name=old.entity_name,
    resampling_time_range=old.resampling_time_range,
    debug_vis=old.debug_vis,
    heading_command=True,
    heading_control_stiffness=old.heading_control_stiffness,
    rel_standing_envs=CROUCH_STANDING_SHARE if crouch else STANDING_SHARE,
    rel_heading_envs=1.0 - YAW_RATE_SHARE,
    ranges=UniformVelocityCommandCfg.Ranges(heading=(-math.pi, math.pi), **OPEN_SPEEDS),
    viz=old.viz,
  )
  cfg.curriculum.pop("command_vel", None)
  cfg.commands["base_height"] = BaseHeightCommandCfg(
    resampling_time_range=(2.0, 5.0), crouch_prob=CROUCH_PROB if crouch else 0.0
  )

  # Actions: all 29 joints; the arms are sometimes moved by random motion instead.
  # Off while playing, so you see the policy's own arms.
  joints = cfg.actions["joint_pos"]
  cfg.actions["joint_pos"] = ArmOverrideJointPositionActionCfg(
    entity_name=joints.entity_name,
    actuator_names=joints.actuator_names,
    scale=joints.scale,
    use_default_offset=True,
    preserve_order=joints.preserve_order,
    override_prob=0.0 if play else ARM_SHARE_WALKING,
    standing_override_prob=0.0 if play else ARM_SHARE_STANDING,
  )

  # Rewards: Unitree's, with posture terms that follow the crouch command and ignore
  # overridden arms, foot clearance measured from the ground under the foot, and
  # small penalties for unsafe steps.
  rewards = cfg.rewards
  rewards["base_height"] = RewardTermCfg(
    func=mdp.base_height_tracking, weight=HEIGHT_TRACKING_WEIGHT, params={"std": HEIGHT_TRACKING_STD}
  )
  rewards["pose"] = RewardTermCfg(
    func=mdp.crouch_aware_posture,
    weight=rewards["pose"].weight,
    params={**rewards["pose"].params, "height_command_name": "base_height"},
  )
  rewards["stand_still"] = RewardTermCfg(
    func=mdp.crouch_aware_stand_still,
    weight=rewards["stand_still"].weight,
    params={**rewards["stand_still"].params, "height_command_name": "base_height"},
  )
  rewards["foot_clearance"] = RewardTermCfg(
    func=mdp.feet_clearance_terrain,
    weight=rewards["foot_clearance"].weight,
    params={
      "target_height": FOOT_CLEARANCE_TARGET,
      "sensor_names": FOOT_SENSOR_NAMES,
      "command_name": "twist",
      "command_threshold": 0.1,
      "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITES),
    },
  )
  rewards["body_ang_vel"].weight = TORSO_ANG_VEL_WEIGHT
  rewards["foot_on_edge"] = RewardTermCfg(
    func=mdp.foot_on_edge,
    weight=EDGE_WEIGHT,
    params={
      "sensor_names": FOOT_SENSOR_NAMES,
      "patch_shape": grid_shape(FOOT_PATCH_SIZE, FOOT_PATCH_RESOLUTION),
      "contact_sensor_name": "feet_ground_contact",
      "edge_height": EDGE_HEIGHT,
    },
  )
  rewards["foot_stumble"] = RewardTermCfg(
    func=mdp.foot_stumble, weight=STUMBLE_WEIGHT, params={"contact_sensor_name": "feet_ground_contact"}
  )
  rewards["arm_idle"] = RewardTermCfg(func=mdp.arm_idle, weight=ARM_IDLE_WEIGHT)

  # Sim-to-real: late joint commands and off-nominal motor gains, drawn per episode.
  if not play:
    _delay_commands(cfg)
    cfg.events["pd_gains"] = EventTermCfg(
      func=dr.pd_gains, mode="reset", params={"kp_range": PD_GAIN_SCALE, "kd_range": PD_GAIN_SCALE}
    )
  return cfg


def _use_world(cfg: ManagerBasedRlEnvCfg, world: TerrainGeneratorCfg, play: bool) -> None:
  """Put a generated world under the robots. Training: robots start on the easy
  rows and move up as they succeed. Play: a small random sample of the world."""
  fixed_level = os.environ.get("G1_PLAY_TERRAIN_LEVEL") if play else None
  world.curriculum = not play
  if play:
    if fixed_level is None:
      world.num_rows, world.num_cols = 4, 5
    else:
      # Keep the full 10-tile lane length, with one column instead of eleven.
      # Every tile is sampled at the selected training difficulty.
      level = int(fixed_level)
      world.num_rows, world.num_cols = 10, 1
      world.difficulty_range = (level / 10, (level + 1) / 10)
      if seed := os.environ.get("G1_PLAY_TERRAIN_SEED"):
        world.seed = int(seed)
    # The default robot pose can overlap a part before the first lane reset.
    # Reserve enough contacts for that initial MuJoCo Warp conversion.
    cfg.sim.nconmax = 512 if fixed_level is not None else 128
    if fixed_level is not None:
      cfg.viewer.distance = 3.0
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_generator = world
  cfg.scene.terrain.max_init_terrain_level = START_LEVEL
  if not play and (selected := os.environ.get("G1_TRAIN_START_LEVEL")) is not None:
    level = int(selected)
    if not 0 <= level < world.num_rows:
      raise ValueError(f"G1_TRAIN_START_LEVEL must be 0–{world.num_rows - 1}")
    cfg.events["start_terrain_level"] = EventTermCfg(
      func=lanes.set_initial_terrain_level, mode="startup", params={"level": level}
    )


def _use_lanes(cfg: ManagerBasedRlEnvCfg, play: bool) -> None:
  """Lane worlds: start on the tile's flat spots, walk along the lane, and move
  between rows by distance covered from the start."""
  twist = cfg.commands["twist"]
  assert isinstance(twist, lanes.LaneVelocityCommandCfg)
  twist.lane_prob = LANE_SHARE
  twist.rel_heading_envs = 0.9  # turning on the spot in a 0.8 m corridor: rarely
  twist.ranges = UniformVelocityCommandCfg.Ranges(heading=(-math.pi, math.pi), **LANE_SPEEDS)
  fixed_level = play and os.environ.get("G1_PLAY_TERRAIN_LEVEL") is not None
  spawn = EventTermCfg(
    func=envs_mdp.reset_root_state_from_flat_patches,
    mode="reset",
    params={"patch_name": "spawn", "pose_range": {"yaw": (-math.pi, math.pi)}, "velocity_range": {}},
  )
  # Order matters: pick the tile (play only), place the robot, then note where it starts.
  events = dict(cfg.events)
  first = {k: events.pop(k) for k in ("randomize_terrain",) if k in events}
  if fixed_level:
    first["randomize_terrain"] = EventTermCfg(
      func=lanes.spawn_at_lane_start, mode="reset"
    )
  events.pop("reset_base", None)
  cfg.events = {
    **first,
    "reset_base": spawn,
    **events,
    "mark_start": EventTermCfg(func=lanes.mark_start, mode="reset"),
  }
  if not play:
    cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
      func=lanes.lane_terrain_levels, params={"command_name": "twist"}
    )


# --- The tasks --------------------------------------------------------------------


def flat_env_cfg(play: bool = False, crouch: bool = False) -> ManagerBasedRlEnvCfg:
  """Flat ground, with Unitree's flat-ground simulator settings. The height map
  stays (it reads flat), so the model has the same inputs as on every other task."""
  cfg = _base_cfg(play, crouch)
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None
  cfg.events.pop("randomize_terrain", None)
  cfg.curriculum.pop("terrain_levels", None)
  cfg.sim.njmax, cfg.sim.nconmax = 300, None
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  return cfg


def ramp_env_cfg(play: bool = False, crouch: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = _base_cfg(play, crouch)
  _use_world(cfg, worlds.ramp_world_cfg(), play)
  _use_lanes(cfg, play)
  return cfg


def stairs_env_cfg(play: bool = False, crouch: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = _base_cfg(play, crouch)
  _use_world(cfg, worlds.stairs_world_cfg(), play)
  _use_lanes(cfg, play)
  return cfg


def open_env_cfg(play: bool = False, crouch: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = _base_cfg(play, crouch)
  _use_world(cfg, worlds.open_world_cfg(), play)
  _use_lanes(cfg, play)
  return cfg


def open_heightmap_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Open lanes with the original G1-Rough-HeightMap policy layout.

  Retain its pelvis-relative scan, observation order, and 29 joint actions.
  Use Open's lane terrain and commands, with an extra arm posture penalty.
  No crouch or arm-override terms are introduced.
  """
  cfg = g1_rough_heightmap_env_cfg(play=play)
  # Only this task tags step-over beams as geom group 1. Keep them in the
  # existing height scan and foot-ground rays, then add beam-only sole rays.
  assert cfg.scene.sensors is not None
  for sensor in cfg.scene.sensors:
    if sensor.name in {"terrain_scan", *FOOT_SENSOR_NAMES}:
      sensor.include_geom_groups = (0, 1)
  cfg.scene.sensors += foot_beam_sensor_cfgs()
  cfg.rewards["arm_pose"] = RewardTermCfg(
    func=mdp.arm_pose_deviation,
    weight=OPEN_HEIGHTMAP_ARM_POSE_WEIGHT,
    params={"asset_cfg": SceneEntityCfg(
      "robot", joint_names=(r".*_shoulder_.*", r".*_elbow_joint")
    )},
  )
  cfg.rewards["beam_clearance"] = RewardTermCfg(
    func=mdp.feet_clearance_over_beams,
    weight=-2.0,
    params={
      "sensor_names": BEAM_SENSOR_NAMES,
      "target_height": 0.12,
      "contact_sensor_name": "feet_ground_contact",
      "contact_cost": 1.0,
      "asset_cfg": SceneEntityCfg("robot", site_names=("left_foot", "right_foot")),
    },
  )
  old_twist = cfg.commands["twist"]
  assert isinstance(old_twist, UniformVelocityCommandCfg)
  cfg.commands["twist"] = lanes.LaneVelocityCommandCfg(
    entity_name=old_twist.entity_name,
    resampling_time_range=old_twist.resampling_time_range,
    debug_vis=old_twist.debug_vis,
    heading_command=True,
    heading_control_stiffness=old_twist.heading_control_stiffness,
    rel_standing_envs=old_twist.rel_standing_envs,
    rel_heading_envs=old_twist.rel_heading_envs,
    ranges=old_twist.ranges,
    viz=old_twist.viz,
  )
  cfg.curriculum.pop("command_vel", None)
  _use_world(cfg, worlds.open_world_cfg(beam_group=1), play)
  _use_lanes(cfg, play)
  assert cfg.scene.terrain is not None
  world = cfg.scene.terrain.terrain_generator
  assert world is not None
  cfg.terminations["lane_bounds"] = TerminationTermCfg(
    func=lanes.outside_lane_bounds,
    params={"half_length": world.num_rows * world.size[0] / 2 + 0.15,
            "half_width": worlds.LANE_WIDTH / 2 + 0.15},
  )
  return cfg


def open_heightmap_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Keep the rough height-map MLP/PPO while logging this task separately."""
  cfg = g1_rough_heightmap_ppo_runner_cfg()
  cfg.experiment_name = "g1_open_heightmap"
  return cfg


def open_maze_heightmap_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Winding, walled Open lanes; same policy inputs and actions as Open-HeightMap."""
  cfg = open_heightmap_env_cfg(play=play)
  _use_world(cfg, worlds.maze_world_cfg(preview_start_only=play), play)
  assert cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None
  world = cfg.scene.terrain.terrain_generator
  fixed_level = int(os.environ["G1_PLAY_TERRAIN_LEVEL"]) if play and "G1_PLAY_TERRAIN_LEVEL" in os.environ else None
  twist = cfg.commands["twist"]
  assert isinstance(twist, lanes.LaneVelocityCommandCfg)
  cfg.commands["twist"] = lanes.MazeVelocityCommandCfg(
    entity_name=twist.entity_name,
    resampling_time_range=twist.resampling_time_range,
    debug_vis=twist.debug_vis,
    heading_command=True,
    heading_control_stiffness=2.0,
    rel_standing_envs=0.0,
    rel_heading_envs=1.0,
    ranges=UniformVelocityCommandCfg.Ranges(
      lin_vel_x=(0.0, 0.60), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-1.0, 1.0), heading=(-math.pi, math.pi)
    ),
    viz=twist.viz,
    lane_prob=1.0,
    keep_direction_prob=1.0,
    num_rows=world.num_rows,
    tile_length=world.size[0],
    fixed_level=fixed_level,
  )
  cfg.rewards["wall_proximity"] = RewardTermCfg(
    func=mdp.maze_wall_proximity,
    weight=-0.8,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=(
        "pelvis", "left_hip_yaw_link", "right_hip_yaw_link",
        "left_knee_link", "right_knee_link", "left_elbow_link", "right_elbow_link",
        "left_wrist_roll_link", "right_wrist_roll_link",
      )),
      "num_rows": world.num_rows,
      "tile_length": world.size[0],
      "fixed_level": fixed_level,
    },
  )
  return cfg


def open_maze_heightmap_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = open_heightmap_ppo_runner_cfg()
  cfg.experiment_name = "g1_open_maze_heightmap"
  return cfg


def _v2_rewards(cfg: ManagerBasedRlEnvCfg) -> None:
  """The v2 reward changes for the Open and Maze height-map tasks (inputs unchanged).

  - Look-ahead (rays in front of each sole, rewards only): the swing foot's
    clearance target rises in front of step-over beams and steps up, and the gait
    clock lets go while a beam is near.
  - Hips, wrists: penalize hip yaw/roll and wrist joints away from the default
    pose. The maze policies drift to ~1 rad toes-out and ~0.9 rad bent wrists,
    which Unitree's posture reward no longer notices.
  - A steadier torso: body orientation weight -1 -> V2_ORIENTATION_WEIGHT.
  - Velocity tracking ignores vertical speed, so climbing stairs isn't paid less
    than standing in front of them, and is narrower (V2_TRACKING_STD), so
    stopping at a riser or drop while told to walk pays little.
  - Beam clearance and the raised look-ahead targets (beams and steps) are for
    the sole's lowest point (toe or heel), not the foot site, and the beam lift
    part gets its own term (beam_lift).
  - Footholds: foot_on_edge penalizes a planted foot partly over a tread edge or
    against a riser.
  """
  assert cfg.scene.sensors is not None
  cfg.scene.sensors += foot_beam_ahead_sensor_cfgs() + foot_step_ahead_sensor_cfgs()
  clearance = cfg.rewards["foot_clearance"]
  clearance.func = mdp.feet_clearance_lookahead
  clearance.params = {
    **clearance.params,
    "beam_ahead_sensor_names": BEAM_AHEAD_SENSOR_NAMES,
    "beam_margin": BEAM_LOOKAHEAD_MARGIN,
    "step_ahead_sensor_names": STEP_AHEAD_SENSOR_NAMES,
    "step_patch_shape": grid_shape(STEP_AHEAD_SIZE, FOOT_PATCH_RESOLUTION),
    "step_margin": STEP_LOOKAHEAD_MARGIN,
    "edge_height": EDGE_HEIGHT,
    "sole": True,
  }
  beams = cfg.rewards["beam_clearance"]
  beams.params = {**beams.params, "sole": True, "target_height": BEAM_LOOKAHEAD_MARGIN}
  # The same shortfall without the contact cost, weighted on its own: in
  # beam_clearance the contact cost is ~98% of the term and the lift ~1%.
  cfg.rewards["beam_lift"] = RewardTermCfg(
    func=mdp.feet_clearance_over_beams,
    weight=V2_BEAM_LIFT_WEIGHT,
    params={**beams.params, "contact_cost": 0.0, "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITES)},
  )
  # Stairs: a foot standing with part of its sole over a tread edge or against a
  # riser (as in the G1-Comp tasks, which the Open height-map tasks didn't have).
  cfg.rewards["foot_on_edge"] = RewardTermCfg(
    func=mdp.foot_on_edge,
    weight=V2_EDGE_WEIGHT,
    params={
      "sensor_names": FOOT_SENSOR_NAMES,
      "patch_shape": grid_shape(FOOT_PATCH_SIZE, FOOT_PATCH_RESOLUTION),
      "contact_sensor_name": "feet_ground_contact",
      "edge_height": EDGE_HEIGHT,
    },
  )
  gait = cfg.rewards["foot_gait"]
  gait.func = mdp.feet_gait_free_near_beams
  gait.params = {**gait.params, "beam_sensor_names": BEAM_SENSOR_NAMES + BEAM_AHEAD_SENSOR_NAMES}
  cfg.rewards["hip_pose"] = RewardTermCfg(
    func=mdp.arm_pose_deviation,
    weight=HIP_POSE_WEIGHT,
    params={"asset_cfg": SceneEntityCfg("robot", joint_names=(r".*_hip_yaw_joint", r".*_hip_roll_joint"))},
  )
  cfg.rewards["arm_pose"].params = {"asset_cfg": SceneEntityCfg(
    "robot", joint_names=(r".*_shoulder_.*", r".*_elbow_joint", r".*_wrist_.*")
  )}
  cfg.rewards["body_orientation_l2"].weight = V2_ORIENTATION_WEIGHT
  cfg.rewards["track_linear_velocity"].func = mdp.track_linear_velocity_xy
  cfg.rewards["track_linear_velocity"].params["std"] = V2_TRACKING_STD


def open_heightmap_v2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Open lanes (stairs, course ramps, straight/diagonal/V beams, sills) with the v2
  rewards, more all-stairs lanes (V2_OPEN_LANE_COLUMNS), and turns on the spot
  (V2_TURN_IN_PLACE_PROB)."""
  cfg = open_heightmap_env_cfg(play=play)
  _v2_rewards(cfg)
  assert cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None
  lanes_by_kind = cfg.scene.terrain.terrain_generator.sub_terrains
  for kind, columns in V2_OPEN_LANE_COLUMNS.items():
    # mjlab normalizes in place (so it must be a float); with 11 columns these are column counts.
    lanes_by_kind[kind].proportion = float(columns)
  twist = cfg.commands["twist"]
  assert isinstance(twist, lanes.LaneVelocityCommandCfg)
  twist.turn_in_place_prob = V2_TURN_IN_PLACE_PROB
  return cfg


def open_heightmap_v2_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = open_heightmap_ppo_runner_cfg()
  cfg.experiment_name = "g1_open_heightmap_v2"
  return cfg


def open_maze_heightmap_v2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """The maze with the v2 rewards; same inputs and actions as Open-Maze-HeightMap."""
  cfg = open_maze_heightmap_env_cfg(play=play)
  _v2_rewards(cfg)
  return cfg


def open_maze_heightmap_v2_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = open_heightmap_ppo_runner_cfg()
  cfg.experiment_name = "g1_open_maze_heightmap_v2"
  return cfg


# --- Noisy v3: the v2 rewards with the student elevation map on the actor ---------
V3_HIP_POSE_WEIGHT = -0.1  # v2: -0.5. 10992's splayed hips (~0.4-0.7 rad) cost -0.14/s, not -0.71/s
WALL_CONTACT_WEIGHT = -3.0  # any robot-to-wall contact (kartik/rpl), so walls aren't used for support
# Mixed-Noisy-HeightMap-v3: columns of each kind, odd in total (worlds._lanes), maze last.
V3_MIXED_COLUMNS = {"mixed": 4, "stairs": 5, "ramps": 2, "maze": 4}


def _noisy_v3(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  """v2 -> v3: a softer hip pose penalty and a wall contact penalty, and the actor's
  height scan comes from the student elevation map (kartik/rpl's StudentHeightMap:
  head-LiDAR visibility, memory, 3 Hz updates, foot/inpaint fill, height and pose
  noise) as a single 693-value scan. The critic keeps the true terrain scan, so the
  inputs stay 791 (actor) and 806 (critic) and v2 checkpoints load unchanged."""
  from .student_mapping.observation import attach_student_map

  cfg.rewards["hip_pose"].weight = V3_HIP_POSE_WEIGHT
  assert cfg.scene.sensors is not None
  cfg.scene.sensors += (ContactSensorCfg(
    name="wall_contact",
    primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="lane_walls"),
    fields=("found", "force"),
    reduce="maxforce",
    history_length=4,
  ),)
  cfg.rewards["wall_contact"] = RewardTermCfg(
    func=mdp.wall_contact_penalty,
    weight=WALL_CONTACT_WEIGHT,
    params={"sensor_name": "wall_contact", "force_threshold": 10.0},
  )
  cfg = attach_student_map(cfg)
  # Step-over beams are geom group 1 here; the true scan sees them too.
  next(s for s in cfg.scene.sensors if s.name == "student_map_probe").include_geom_groups = (0, 1)
  return cfg


def open_noisy_heightmap_v3_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  return _noisy_v3(open_heightmap_v2_env_cfg(play=play))


def open_maze_noisy_heightmap_v3_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  return _noisy_v3(open_maze_heightmap_v2_env_cfg(play=play))


def mixed_noisy_heightmap_v3_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Open-HeightMap-v2's lanes and the maze in one world (V3_MIXED_COLUMNS), so
  stairs and doors are trained together instead of one after the other. Robots
  on maze columns follow the maze route and get its wall proximity penalty;
  the rest get Open's lane commands. Playback is the Open task (watch doors with
  G1-Open-Maze-Noisy-HeightMap-v3): random play tiles have no fixed columns."""
  if play:
    return open_noisy_heightmap_v3_env_cfg(play=True)
  cfg = open_heightmap_v2_env_cfg()
  world = worlds.open_maze_world_cfg(V3_MIXED_COLUMNS)
  _use_world(cfg, world, play)
  maze_columns = worlds.curriculum_columns(world, "maze")
  twist = cfg.commands["twist"]
  assert isinstance(twist, lanes.LaneVelocityCommandCfg)
  cfg.commands["twist"] = lanes.OpenMazeVelocityCommandCfg(
    **{f.name: getattr(twist, f.name) for f in dataclasses.fields(twist)},
    num_rows=world.num_rows,
    tile_length=world.size[0],
    maze_columns=maze_columns,
  )
  wall = open_maze_heightmap_env_cfg().rewards["wall_proximity"]
  wall.params = {**wall.params, "columns": maze_columns}
  cfg.rewards["wall_proximity"] = wall
  return _noisy_v3(cfg)


def noisy_heightmap_v3_ppo_runner_cfg(experiment_name: str) -> RslRlOnPolicyRunnerCfg:
  cfg = open_heightmap_ppo_runner_cfg()
  cfg.experiment_name = experiment_name
  return cfg


def rough_env_cfg(play: bool = False, crouch: bool = False) -> ManagerBasedRlEnvCfg:
  """Open fields: commands in any direction, Unitree's terrain curriculum."""
  cfg = _base_cfg(play, crouch)
  _use_world(cfg, worlds.rough_world_cfg(), play)
  return cfg


def very_rough_env_cfg(play: bool = False, crouch: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = _base_cfg(play, crouch)
  _use_world(cfg, worlds.very_rough_world_cfg(), play)
  return cfg


def competition_env_cfg(play: bool = False, crouch: bool = False) -> ManagerBasedRlEnvCfg:
  """The course itself (one copy, shared: each robot is simulated in its own
  world, so they never touch). Robots start anywhere along it. No curriculum."""
  cfg = _base_cfg(play, crouch)
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_generator = course_terrains_cfg()
  cfg.events.pop("randomize_terrain", None)
  cfg.sim.nconmax = 128  # walls, stair side panels
  _use_lanes(cfg, play)
  cfg.curriculum.pop("terrain_levels", None)
  return cfg


def runner_cfg(task_id: str) -> RslRlOnPolicyRunnerCfg:
  """Unitree's PPO settings; runs are saved under logs/rsl_rl/<task name, lower case>/."""
  cfg = unitree_g1_ppo_runner_cfg()
  cfg.experiment_name = task_id.lower().replace("-", "_")
  cfg.actor.distribution_cfg["init_std"] = INIT_NOISE_STD
  cfg.algorithm.class_name = "g1_comp.policy:CompPPO"  # mirror augmentation + fixed input scales
  return cfg


_WORLDS: dict[str, Callable[..., ManagerBasedRlEnvCfg]] = {
  "Flat": flat_env_cfg,
  "Ramp": ramp_env_cfg,
  "Stairs": stairs_env_cfg,
  "Open": open_env_cfg,
  "Rough": rough_env_cfg,
  "VeryRough": very_rough_env_cfg,
  "Competition": competition_env_cfg,
}

# Task name -> config factory taking play=False/True.
TASKS: dict[str, Callable[..., ManagerBasedRlEnvCfg]] = {}
for _name, _make in _WORLDS.items():
  TASKS[_name] = partial(_make, crouch=False)
  TASKS[f"{_name}-Crouch"] = partial(_make, crouch=True)
