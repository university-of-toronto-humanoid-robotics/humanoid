"""Observation and reward terms for the G1 competition tasks."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat
from src.tasks.velocity.mdp.rewards import feet_gait, variable_posture

from .actions import ARM_JOINTS, crouch_columns
from . import worlds

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.reward_manager import RewardTermCfg
  from mjlab.sensor import ContactSensor, RayCastSensor

  from .commands import BaseHeightCommand

_NO_GROUND = 1.0  # m; clearance reported when no ray under a foot hits anything


def _torso_tilt(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Angle between the pelvis up-axis and the world up-axis, in radians. [B]"""
  up = env.scene["robot"].data.projected_gravity_b[:, 2]
  return torch.acos((-up).clamp(-1.0, 1.0))


def upright_recovery(env: ManagerBasedRlEnv, min_tilt: float) -> torch.Tensor:
  """How much a tilted robot straightened during this step, in radians.

  Zero while the robot was already upright, and on the first step after a
  reset (the stored tilt would still be the previous episode). The actor has
  no terrain scan, so this is the signal for standing back up after a beam or
  a ramp knocks it over.
  """
  tilt = _torso_tilt(env)
  prev = getattr(env, "_upright_tilt", None)
  if prev is None or prev.shape != tilt.shape:
    env._upright_tilt = tilt.detach().clone()
    return torch.zeros_like(tilt)
  first = env.episode_length_buf <= 1
  reward = (prev - tilt).clamp(min=0.0) * (prev > min_tilt).float() * (~first).float()
  env._upright_tilt = tilt.detach().clone()
  return reward


def arm_pose_deviation(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """Squared displacement of the selected joints (shoulders and elbows, or the
  hips in Open-Maze-HeightMap-v2) from the robot's default pose."""
  robot = env.scene[asset_cfg.name]
  joints = asset_cfg.joint_ids
  return torch.sum(
    torch.square(robot.data.joint_pos[:, joints] - robot.data.default_joint_pos[:, joints]),
    dim=1,
  )


def wall_contact_penalty(
  env: ManagerBasedRlEnv, sensor_name: str, force_threshold: float = 10.0
) -> torch.Tensor:
  """Fraction of recent physics substeps with a robot-to-wall contact.

  The sensor targets only lane walls and door leaves, leaving intended stair,
  ramp, beam, and floor contacts unpenalized. A small force threshold ignores
  incidental noise.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.force_history is not None
  force = torch.linalg.vector_norm(sensor.data.force_history, dim=-1)
  return (force > force_threshold).any(dim=1).float().mean(dim=1)


def foot_clearance(env: ManagerBasedRlEnv, sensor_names: tuple[str, ...]) -> torch.Tensor:
  """Height of each foot above the highest ground point under its sole. [B, F]

  Unitree's foot_height uses world z, which is wrong on stairs: a foot resting
  on the third step looks 0.6 m "high".
  """
  out = []
  for name in sensor_names:
    sensor: RayCastSensor = env.scene[name]
    data = sensor.data
    hit_z = torch.where(data.distances >= 0, data.hit_pos_w[..., 2], -torch.inf)
    clearance = data.pos_w[:, 2] - hit_z.max(dim=1).values
    out.append(torch.where(torch.isfinite(clearance), clearance, _NO_GROUND))
  return torch.stack(out, dim=1)


def feet_clearance_terrain(
  env: ManagerBasedRlEnv,
  target_height: float,
  sensor_names: tuple[str, ...],
  command_name: str | None = None,
  command_threshold: float = 0.1,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  """Penalize swing-foot height away from `target_height` above the ground below.

  Same as Unitree's feet_clearance (weighted by foot speed, off when standing),
  but measured from the ground under the foot instead of world z = 0.
  """
  asset = env.scene[asset_cfg.name]
  clearance = foot_clearance(env, sensor_names)  # [B, F]
  speed = torch.norm(asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2], dim=-1)  # [B, F]
  cost = torch.sum(torch.abs(clearance - target_height) * speed, dim=1)
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      moving = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2]) > command_threshold
      cost = cost * moving.float()
  return cost


SOLE_GEOMS = (r"left_foot\d+_collision", r"right_foot\d+_collision")  # capsules from heel to toe


def sole_bottom_z(env: ManagerBasedRlEnv, asset_name: str = "robot") -> torch.Tensor:
  """World z of the lowest point of each sole (left, right), over all of the
  foot's collision capsules, so a pitched foot counts by its toe or heel. [B, 2]"""
  robot = env.scene[asset_name]
  cache = getattr(env, "_g1_sole_geoms", None)
  if cache is None:
    ids = [robot.find_geoms(pattern)[0] for pattern in SOLE_GEOMS]
    assert ids[0] and len(ids[0]) == len(ids[1]), "foot collision capsules not found"
    size = env.sim.mj_model.geom_size[robot.indexing.geom_ids[torch.tensor(ids)].cpu().numpy()]  # [2, G, 3]
    size = torch.as_tensor(size, device=env.device, dtype=torch.float32)
    cache = (torch.tensor(ids, device=env.device), size[..., 0], size[..., 1])  # ids, radius, half-length
    env._g1_sole_geoms = cache
  ids, radius, half = cache
  pos = robot.data.geom_pos_w[:, ids]  # [B, 2, G, 3]
  quat = robot.data.geom_quat_w[:, ids]
  # z of each capsule's axis (its local z): w^2 - x^2 - y^2 + z^2 term of the rotation matrix.
  w, x, y, z = quat.unbind(-1)
  axis_z = (w * w - x * x - y * y + z * z).abs()
  return (pos[..., 2] - axis_z * half - radius).amin(dim=-1)


def feet_clearance_over_beams(
  env: ManagerBasedRlEnv,
  sensor_names: tuple[str, ...],
  target_height: float,
  contact_sensor_name: str,
  contact_cost: float,
  asset_cfg: SceneEntityCfg,
  sole: bool = False,
) -> torch.Tensor:
  """Penalize low moving feet and foot contact over step-over beams only.

  Beam-only ray patches distinguish the beams from ramps, stairs, and floor.
  The term is zero where no beam lies under the sole; the policy still receives
  its usual terrain clearance reward everywhere else. With `sole`, the height
  is that of the sole's lowest point (toe or heel) instead of the foot site.
  """
  robot = env.scene[asset_cfg.name]
  foot_z = sole_bottom_z(env, asset_cfg.name) if sole else robot.data.site_pos_w[:, asset_cfg.site_ids, 2]
  speed = torch.norm(robot.data.site_lin_vel_w[:, asset_cfg.site_ids, :2], dim=-1)
  contact: ContactSensor = env.scene[contact_sensor_name]
  assert contact.data.found is not None
  costs = []
  for foot, name in enumerate(sensor_names):
    rays: RayCastSensor = env.scene[name]
    hit_z = torch.where(rays.data.distances >= 0, rays.data.hit_pos_w[..., 2], -torch.inf)
    beam_z = hit_z.amax(dim=1)
    over_beam = torch.isfinite(beam_z)
    beam_z = torch.where(over_beam, beam_z, foot_z[:, foot])
    shortfall = torch.relu(target_height - (foot_z[:, foot] - beam_z))
    costs.append(
      torch.where(over_beam, shortfall * speed[:, foot] + contact_cost * contact.data.found[:, foot].float(), 0.0)
    )
  return torch.stack(costs, dim=1).sum(dim=1)


def _beam_top(env: ManagerBasedRlEnv, sensor_names: tuple[str, ...]) -> torch.Tensor:
  """Highest beam top (world z) each beam-only ray patch sees; -inf if none. [B, F]"""
  out = []
  for name in sensor_names:
    data = env.scene[name].data
    out.append(torch.where(data.distances >= 0, data.hit_pos_w[..., 2], -torch.inf).amax(dim=1))
  return torch.stack(out, dim=1)


def _moving(env: ManagerBasedRlEnv, command_name: str, command_threshold: float) -> torch.Tensor:
  """1 where the robot is told to move (|v_xy| + |w_z| above the threshold). [B]"""
  command = env.command_manager.get_command(command_name)
  return (torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2]) > command_threshold).float()


def _step_top(
  env: ManagerBasedRlEnv, sensor_names: tuple[str, ...], patch_shape: tuple[int, int], edge_height: float
) -> torch.Tensor:
  """Ground height (world z) just past the first step up in each patch: going
  forward along each row of rays, the first rise of more than `edge_height`
  between neighbours. Only the first, so a stair asks for one riser at a time.
  -inf where there is none. Slopes have no such rise (15 deg: ~1 cm between
  points 4 cm apart), so ramps never count. [B, F]"""
  rows, cols = patch_shape
  out = []
  for name in sensor_names:
    data = env.scene[name].data
    # A ray that hits nothing (or starts inside a wall) reads as a deep drop.
    z = torch.where(data.distances >= 0, data.hit_pos_w[..., 2], data.pos_w[:, 2:3] - 3.0)
    grid = z.view(-1, rows, cols)  # columns go forward
    up = grid[:, :, 1:] - grid[:, :, :-1] > edge_height
    first = up.float().argmax(dim=2, keepdim=True)  # first rise in each row
    after = torch.gather(grid, 2, first + 1).squeeze(2)  # [B, rows]
    out.append(torch.where(up.any(dim=2), after, -torch.inf).amax(dim=1))
  return torch.stack(out, dim=1)


def track_linear_velocity_xy(env: ManagerBasedRlEnv, std: float, command_name: str,
                             asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """Unitree's track_linear_velocity without its vertical-speed error.

  Theirs adds 2 vz² to the error, which on stairs pays less for climbing at the
  commanded speed (0.4 m/s up 20/24 cm steps: exp(-0.22/0.25) = 0.41) than for
  standing at the bottom (exp(-0.16/0.25) = 0.53).
  """
  command = env.command_manager.get_command(command_name)
  error = torch.sum(torch.square(command[:, :2] - env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, :2]), dim=1)
  return torch.exp(-error / std**2)


def feet_clearance_lookahead(
  env: ManagerBasedRlEnv,
  target_height: float,
  sensor_names: tuple[str, ...],
  beam_ahead_sensor_names: tuple[str, ...],
  beam_margin: float,
  command_name: str,
  step_ahead_sensor_names: tuple[str, ...] = (),
  step_patch_shape: tuple[int, int] = (0, 0),
  step_margin: float = 0.0,
  edge_height: float = 0.05,
  command_threshold: float = 0.1,
  sole: bool = False,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  """feet_clearance_terrain, with the target raised in front of beams and steps up.

  While the patch in front of a foot sees a beam, that foot's target height
  (above the ground under it) becomes `beam_margin` above the beam top, if that
  is more than `target_height`. Without it the usual 10 cm swing peaks at about
  the beam's own height, and the toe catches it. Over the beam the ground under
  the foot is the beam, so the normal target applies from its top.

  Steps up work the same way with the ground patch in front of the sole: where it
  has a step edge, the target is `step_margin` above the highest ground it sees
  (a 20 cm riser asks for a 28 cm swing instead of 10 cm into the riser). Steps
  down and ramps keep the normal target.

  With `sole`, both raised targets (beam and step) are for the sole's lowest
  point (toe or heel) instead of the foot site: they rise by however far that
  point hangs below the site. The normal target stays at the site.
  """
  asset = env.scene[asset_cfg.name]
  clearance = foot_clearance(env, sensor_names)  # [B, F]
  foot_z = torch.stack([env.scene[name].data.pos_w[:, 2] for name in sensor_names], dim=1)
  ground_z = foot_z - clearance
  needed = _beam_top(env, beam_ahead_sensor_names) + beam_margin - ground_z  # -inf: no beam ahead
  if step_ahead_sensor_names:
    rise = _step_top(env, step_ahead_sensor_names, step_patch_shape, edge_height) - ground_z
    step_needed = torch.where(rise > edge_height, rise + step_margin, -torch.inf)
    needed = torch.maximum(needed, step_needed)
  if sole:  # raised targets are for the toe or heel: add how far it hangs below the site
    needed = needed + asset.data.site_pos_w[:, asset_cfg.site_ids, 2] - sole_bottom_z(env, asset_cfg.name)
  target = needed.clamp(min=target_height)
  speed = torch.norm(asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2], dim=-1)  # [B, F]
  cost = torch.sum(torch.abs(clearance - target) * speed, dim=1)
  return cost * _moving(env, command_name, command_threshold)


def feet_gait_free_near_beams(
  env: ManagerBasedRlEnv,
  beam_sensor_names: tuple[str, ...],
  period: float,
  offset: list[float],
  threshold: float,
  command_threshold: float,
  command_name: str,
  sensor_name: str,
) -> torch.Tensor:
  """Unitree's feet_gait, not judged while either foot has a beam under or ahead of it.

  Stepping over a 9 cm beam with a 20 cm foot takes a ~0.3 m step, but the gait
  clock's 0.6 s period at 0.4 m/s gives 0.24 m steps. Near a beam the clock no
  longer holds the feet to its rhythm, so a longer swing (or a shorter step to
  line up) costs nothing. The term then pays its full value, as if in time, so
  that approaching a beam is not a loss.
  """
  reward = feet_gait(env, period, offset, threshold, command_threshold, command_name, sensor_name)
  near_beam = torch.isfinite(_beam_top(env, beam_sensor_names)).any(dim=1)
  return torch.where(near_beam, _moving(env, command_name, command_threshold), reward)


def maze_wall_proximity(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg,
  num_rows: int,
  tile_length: float,
  safe_margin: float = 0.12,
  body_radius: float = 0.12,
  fixed_level: int | None = None,
  columns: tuple[int, ...] | None = None,
) -> torch.Tensor:
  """Penalty inside a finite clearance margin from the maze's side walls.

  Sample the pelvis, hips, knees and elbows. The minimum lateral clearance is
  measured to the straight walls, doorway jambs, and open door leaves in the current tile.
  Beyond the margin the penalty is exactly zero, so extra distance is not paid.
  In a world with other lanes too, `columns` gives the maze's terrain columns
  (robots elsewhere get zero).
  """
  terrain = env.scene.terrain
  assert terrain is not None and terrain.env_origins is not None
  robot = env.scene[asset_cfg.name]
  points = robot.data.body_link_pos_w[:, asset_cfg.body_ids, :2]
  x = points[..., 0]
  y = points[..., 1] - terrain.env_origins[:, 1:2]
  grid_x = (x + num_rows * tile_length / 2).clamp(0, num_rows * tile_length - 0.001)
  row = torch.floor(grid_x / tile_length).long()
  local_x = grid_x - row * tile_length
  level = torch.full_like(row, fixed_level) if fixed_level is not None else row
  d = (level.float() + 0.5) / 10
  width = worlds.maze_lane_width(d)
  opening = worlds.maze_gate_width(d)
  offset = worlds.maze_gate_offset(d)
  clearance = width / 2 - y.abs() - body_radius
  for (x0, x1), center, side in zip(
    worlds.MAZE_GATE_X, (offset, -offset), worlds.MAZE_LEAF_SIDES, strict=True
  ):
    near_gate = (local_x >= x0 - body_radius) & (local_x <= x1 + body_radius)
    lower_clearance = y - (center - opening / 2) - body_radius
    upper_clearance = (center + opening / 2) - y - body_radius
    clearance = torch.minimum(
      clearance, torch.where(near_gate, torch.minimum(lower_clearance, upper_clearance), torch.inf)
    )
    if side is not None:
      (ax, ay), (bx, by) = worlds.maze_leaf_endpoints(x0, center, opening, side)
      dx, dy = bx - ax, by - ay
      along = (((local_x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)).clamp(0, 1)
      leaf_distance = torch.sqrt((local_x - (ax + along * dx)).square() + (y - (ay + along * dy)).square())
      clearance = torch.minimum(clearance, leaf_distance - body_radius - worlds.MAZE_LEAF_THICKNESS / 2)
  closest = clearance.amin(dim=1)
  penalty = torch.square(torch.relu((safe_margin - closest) / safe_margin))
  if columns is not None:
    penalty = penalty * torch.isin(terrain.terrain_types, torch.tensor(columns, device=penalty.device))
  return penalty


# --- Crouch command and arm override -----------------------------------------


def arm_override_flag(env: ManagerBasedRlEnv, action_name: str = "joint_pos") -> torch.Tensor:
  """1 while the arms are moved by someone else (training: random motion; robot: IK). [B, 1]"""
  return env.action_manager.get_term(action_name).overridden.float().unsqueeze(1)


def measured_base_height(env: ManagerBasedRlEnv, command_name: str = "base_height") -> torch.Tensor:
  """Pelvis height above the soles, in meters (critic only). [B, 1]"""
  term: BaseHeightCommand = env.command_manager.get_term(command_name)
  return term.measured_height().unsqueeze(1)


def base_height_tracking(
  env: ManagerBasedRlEnv, std: float, command_name: str = "base_height"
) -> torch.Tensor:
  """exp(-(error / std)^2) between the measured and commanded pelvis height.

  Only counts while standing or crouched: walking height is left to Unitree's
  rewards, as before (feet on different stairs make the height ambiguous anyway).
  """
  term: BaseHeightCommand = env.command_manager.get_term(command_name)
  error = term.measured_height() - term.height
  active = term.is_standing() | (term.crouch_depth() > 0.03)
  return torch.exp(-torch.square(error / std)) * active.float()


class _CrouchPose:
  """The reward's target pose: the default pose with the commanded crouch added to
  the leg pitch joints (the same offsets the joint action adds), plus a 0/1 mask of
  the arm joints, all in the reward's joint order."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset = env.scene[cfg.params["asset_cfg"].name]
    _, names = asset.find_joints(cfg.params["asset_cfg"].joint_names)
    self.arm_mask = torch.tensor(
      [any(re.fullmatch(p, n) for p in ARM_JOINTS) for n in names], dtype=torch.float32, device=env.device
    )
    self.crouch_cols, self.crouch_idx = crouch_columns(names, env.device)
    self.crouch_mask = torch.zeros(len(names), device=env.device)
    self.crouch_mask[self.crouch_cols] = 1.0

  def target(self, env, default: torch.Tensor, height_command_name: str) -> torch.Tensor:
    offsets = env.command_manager.get_term(height_command_name).leg_pitch_offsets()
    target = default.clone()
    target[:, self.crouch_cols] += offsets[:, self.crouch_idx]
    return target


def _arm_overridden(env: ManagerBasedRlEnv, action_name: str) -> torch.Tensor:
  return env.action_manager.get_term(action_name).overridden.float().unsqueeze(1)


class crouch_aware_posture(variable_posture):
  """Unitree's posture reward, changed so it doesn't fight the new skills:

  - the target pose follows the crouch command (default pose + crouch offsets on
    the hip/knee/ankle pitch joints), with a little extra tolerance (`crouch_std`
    rad at the deepest crouch) on those joints;
  - while the arms are overridden, arm joints don't count (not the policy's doing).
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.pose = _CrouchPose(cfg, env)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    std_standing,
    std_walking,
    std_running,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    walking_threshold: float = 0.5,
    running_threshold: float = 1.5,
    height_command_name: str = "base_height",
    action_name: str = "joint_pos",
    crouch_std: float = 0.2,
  ) -> torch.Tensor:
    del std_standing, std_walking, std_running  # Resolved in __init__.
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    speed = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    standing = (speed < walking_threshold).float().unsqueeze(1)
    walking = ((speed >= walking_threshold) & (speed < running_threshold)).float().unsqueeze(1)
    running = (speed >= running_threshold).float().unsqueeze(1)
    std = self.std_standing * standing + self.std_walking * walking + self.std_running * running

    depth = env.command_manager.get_term(height_command_name).crouch_depth().unsqueeze(1)
    std = std + crouch_std * depth * self.pose.crouch_mask

    target = self.pose.target(env, self.default_joint_pos[:, asset_cfg.joint_ids], height_command_name)
    error = torch.square(asset.data.joint_pos[:, asset_cfg.joint_ids] - target)
    keep = 1.0 - self.pose.arm_mask * _arm_overridden(env, action_name)
    return torch.exp(-torch.sum(error / std**2 * keep, dim=1) / keep.sum(dim=1))


class crouch_aware_stand_still:
  """Unitree's stand_still penalty (joint offset from the target pose while
  standing), where the target pose follows the crouch command, and the arm joints
  don't count while they are overridden."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self.pose = _CrouchPose(cfg, env)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    command_name: str,
    command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    height_command_name: str = "base_height",
    action_name: str = "joint_pos",
  ) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    target = self.pose.target(env, asset.data.default_joint_pos[:, asset_cfg.joint_ids], height_command_name)
    offset = asset.data.joint_pos[:, asset_cfg.joint_ids] - target
    weight = 1.0 - self.pose.arm_mask * _arm_overridden(env, action_name)
    cost = torch.sum(torch.square(offset) * weight, dim=1)
    command = env.command_manager.get_command(command_name)
    speed = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    return cost * (speed <= command_threshold).float()


def skills_curriculum(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  start_iteration: int,
  full_iteration: int,
  standing_share: float,
  arm_override_share: float,
  crouch_prob: float,
  steps_per_iteration: int = 24,
  velocity_command_name: str = "twist",
  height_command_name: str = "base_height",
  action_name: str = "joint_pos",
) -> dict[str, torch.Tensor]:
  """Bring in standing, crouching and arm override gradually, after walking.

  Before `start_iteration` the task is Unitree's (5% standing, no crouch, arms
  always the policy's); by `full_iteration` the shares reach their targets.
  Starting with them all on made the young policy learn to fall fast instead.
  """
  del env_ids  # Unused.
  iteration = env.common_step_counter / steps_per_iteration
  progress = min(max((iteration - start_iteration) / max(full_iteration - start_iteration, 1), 0.0), 1.0)
  env.command_manager.get_term(velocity_command_name).cfg.rel_standing_envs = (
    0.05 + progress * (standing_share - 0.05)
  )
  env.command_manager.get_term(height_command_name).cfg.crouch_prob = progress * crouch_prob
  env.action_manager.get_term(action_name).cfg.override_prob = progress * arm_override_share
  return {"skills_progress": torch.tensor(progress)}


class arm_idle:
  """Sum of the policy's squared arm outputs while the arms are overridden. [B]

  Overridden arm outputs do nothing, so nothing else in the reward holds them in
  place: they drifted far from zero in training (run rough2), and the arms jumped
  when the override ended. This pulls them back to the default pose.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    term = env.action_manager.get_term(cfg.params.get("action_name", "joint_pos"))
    self.arm_cols = term._arm_cols

  def __call__(self, env: ManagerBasedRlEnv, action_name: str = "joint_pos") -> torch.Tensor:
    term = env.action_manager.get_term(action_name)
    return torch.sum(torch.square(term.raw_action[:, self.arm_cols]), dim=1) * term.overridden.float()


# --- Critic input in the robot's frame (so it can be mirrored) ----------------


def foot_contact_forces_yaw(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Unitree's foot_contact_forces (sign * log(1 + |f|) per component), with each
  foot's force turned into the robot's heading frame instead of the world frame,
  so a left-right mirror is a sign flip of y. Critic only. [B, feet * 3]"""
  sensor: ContactSensor = env.scene[sensor_name]
  force = sensor.data.force  # [B, feet, 3], world frame (reduce="netforce")
  assert force is not None
  heading = yaw_quat(env.scene["robot"].data.root_link_quat_w)
  heading = heading.unsqueeze(1).expand(-1, force.shape[1], -1)
  local = quat_apply_inverse(heading.reshape(-1, 4), force.reshape(-1, 3)).view_as(force).flatten(1)
  return torch.sign(local) * torch.log1p(torch.abs(local))


# --- Assistive upward force (training only) -----------------------------------


def assist_fraction(env: ManagerBasedRlEnv, max_fraction: float, cutoff_level: float) -> float:
  """Share of the robot's weight carried by the assist force: `max_fraction` when
  the robots' mean terrain level is 0, fading to 0 at `cutoff_level`
  (Watch Your Step, arXiv 2610.29612, p.4). 0 without a terrain curriculum."""
  levels = getattr(env.scene.terrain, "terrain_levels", None) if env.scene.terrain is not None else None
  if levels is None or max_fraction <= 0:
    return 0.0
  mean_level = levels.float().mean().item()
  return max(0.0, min(max_fraction, max_fraction * (1.0 - mean_level / cutoff_level)))


def assist_force(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  max_fraction: float,
  cutoff_level: float,
  body_name: str = "pelvis",
) -> None:
  """Reset event: an upward force on the pelvis, a share of the robot's weight,
  that lasts the whole episode (MuJoCo keeps applied forces until changed). Like
  a harness: young robots survive long enough to learn stepping, and the help is
  gone before the hard terrain. A2CF (arXiv 2506.23125, p.6): on the G1, the top
  terrain level at ~4k iterations instead of ~10k."""
  robot = env.scene["robot"]
  body_ids, _ = robot.find_bodies(body_name)
  if not hasattr(env, "_g1_comp_robot_weight"):
    root = int(robot.indexing.body_ids[body_ids[0]])
    env._g1_comp_robot_weight = float(env.sim.mj_model.body_subtreemass[root]) * 9.81
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  lift = assist_fraction(env, max_fraction, cutoff_level) * env._g1_comp_robot_weight
  forces = torch.zeros(len(env_ids), 1, 3, device=env.device)
  forces[..., 2] = lift
  robot.write_external_wrench_to_sim(forces, torch.zeros_like(forces), env_ids=env_ids, body_ids=body_ids)


def assist_force_log(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor, max_fraction: float, cutoff_level: float
) -> dict[str, torch.Tensor]:
  """Curriculum term that only logs the assist share (TensorBoard: Curriculum/assist)."""
  del env_ids  # Unused.
  return {"weight_share": torch.tensor(assist_fraction(env, max_fraction, cutoff_level))}


# --- Unsafe stepping penalty ---------------------------------------------------
# Our stair treads (24 cm) leave ~3.5 cm around the 20.6 cm foot. Two small
# penalties, after "Omnidirectional Humanoid Locomotion on Stairs via Unsafe
# Stepping Penalty" (arXiv 2603.07928), which reports near-100% safe steps in sim.


def foot_on_edge(
  env: ManagerBasedRlEnv,
  sensor_names: tuple[str, ...],
  patch_shape: tuple[int, int],
  contact_sensor_name: str,
  edge_height: float,
) -> torch.Tensor:
  """Number of feet standing on a step edge: in contact, with neighbouring ground
  points under the sole more than `edge_height` apart (part of the sole hangs over
  a drop or presses against a rise). 15° ramps give ~1 cm, so they don't count. [B]"""
  contact: ContactSensor = env.scene[contact_sensor_name]
  assert contact.data.found is not None
  on_ground = contact.data.found > 0  # [B, feet], [left, right]
  rows, cols = patch_shape
  edges = []
  for name in sensor_names:
    data = env.scene[name].data
    # A ray that hits nothing reads as a deep drop.
    z = torch.where(data.distances >= 0, data.hit_pos_w[..., 2], data.pos_w[:, 2:3] - 3.0)
    grid = z.view(-1, rows, cols)
    along = (grid[:, :, 1:] - grid[:, :, :-1]).abs().flatten(1).amax(dim=1)
    across = (grid[:, 1:, :] - grid[:, :-1, :]).abs().flatten(1).amax(dim=1)
    edges.append(torch.maximum(along, across) > edge_height)
  return (torch.stack(edges, dim=1) & on_ground).float().sum(dim=1)


def foot_stumble(
  env: ManagerBasedRlEnv, contact_sensor_name: str, ratio: float = 5.0, min_force: float = 5.0
) -> torch.Tensor:
  """Number of feet pushed mostly sideways by the ground, e.g. a toe hitting a
  stair riser: horizontal force over `ratio` times the vertical (legged_gym's
  stumble test). [B]"""
  contact: ContactSensor = env.scene[contact_sensor_name]
  force = contact.data.force
  assert force is not None
  horizontal = torch.norm(force[..., :2], dim=-1)
  hit = (horizontal > ratio * force[..., 2].abs()) & (horizontal > min_force)
  return hit.float().sum(dim=1)
