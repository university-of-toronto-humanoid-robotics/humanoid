"""Student observation variants on the existing competition course."""

from __future__ import annotations

from copy import deepcopy

import torch

from mjlab.envs import mdp as envs_mdp
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.utils.noise import GaussianNoiseCfg

from g1_comp.env_cfgs import g1_course_heightmap_env_cfg
from g1_comp.student_mapping.observation import StudentHeightMap, StudentMapCfg, student_probe_cfg


class MidLegCappedStudentHeightMap(StudentHeightMap):
  """Keep the noisy map history, but cap surfaces above the pelvis-knee midpoint."""

  def __call__(self, env, sensor_name: str, map_cfg: StudentMapCfg,
               return_history: bool = False, history_length: int = 5) -> torch.Tensor:
    scan = super().__call__(env, sensor_name, map_cfg, return_history, history_length)
    robot = env.scene["robot"]
    names = list(robot.body_names)
    pelvis_z = robot.data.body_link_pos_w[:, names.index("pelvis"), 2]
    knees_z = robot.data.body_link_pos_w[:, [names.index("left_knee_link"),
                                            names.index("right_knee_link")], 2].mean(dim=1)
    # Map values are pelvis_z - surface_z. The largest allowed surface height
    # is halfway between pelvis and mean knee height, in the current robot pose.
    min_scan_value = (pelvis_z - knees_z).mul(0.5).unsqueeze(1)
    return torch.maximum(scan, min_scan_value)


def clean_student_height_scan(env, sensor_name: str, history_length: int = 5) -> torch.Tensor:
  """Perfect current terrain scan in all temporal channels of the student CNN.

  This is a diagnostic upper bound: all five channels see today's exact terrain,
  rather than a delayed or incomplete map from an earlier time.
  """
  scan = envs_mdp.height_scan(env, sensor_name).clamp(-1.0, 2.0)
  if scan.shape[-1] != 33 * 21:
    raise ValueError(f"Expected a 33 x 21 terrain scan, got {scan.shape[-1]} values")
  scan = scan.reshape(-1, 21, 33).transpose(1, 2).reshape(-1, 33 * 21)
  return scan.repeat(1, history_length)


def add_student_observations(cfg, map_mode: str = "corrupted", *,
                             history_length: int = 5, map_cfg: StudentMapCfg | None = None):
  """Add the trained student's observations to a compatible height-map environment."""
  if map_mode not in ("clean", "corrupted", "corrupted-mid-leg-cap"):
    raise ValueError("map_mode must be clean, corrupted, or corrupted-mid-leg-cap")
  if history_length not in (2, 5):
    raise ValueError("history_length must be 2 or 5")
  student = deepcopy(cfg.observations["actor"])
  student.history_length = None
  student.terms["joint_pos"].history_length = 5
  if map_mode != "clean":
    student.enable_corruption = True
    student.terms["joint_pos"].noise = GaussianNoiseCfg(mean=0.0, std=0.01)
    student.terms["joint_vel"].noise = GaussianNoiseCfg(mean=0.0, std=0.5)
    map_cfg = map_cfg or StudentMapCfg()
    student.terms["height_scan"] = ObservationTermCfg(
      func=(MidLegCappedStudentHeightMap if map_mode == "corrupted-mid-leg-cap" else StudentHeightMap),
      params={"sensor_name": "student_map_probe", "map_cfg": map_cfg,
              "return_history": True, "history_length": history_length},
      clip=(-1.0, 2.0),
    )
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (student_probe_cfg(map_cfg),)
  else:
    student.enable_corruption = False
    student.terms["height_scan"] = ObservationTermCfg(
      func=clean_student_height_scan,
      params={"sensor_name": "terrain_scan", "history_length": history_length},
      clip=(-1.0, 2.0),
    )
  cfg.observations["student"] = student
  return cfg


def student_course_env_cfg(map_mode: str = "corrupted",
                           map_cfg: StudentMapCfg | None = None,
                           history_length: int = 5):
  """Preserve the competition course and route, adding student observations."""
  return add_student_observations(g1_course_heightmap_env_cfg(play=True), map_mode,
                                  history_length=history_length, map_cfg=map_cfg)
