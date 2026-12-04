"""Check whether course fine-tuning retained the isolated terrain skills."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import torch

import _setup  # noqa: F401
from evaluation.student_course import add_student_observations
from g1_comp.env_cfgs import g1_flat_heightmap_env_cfg
from g1_comp.rpl import rpl_env_cfg
from g1_comp.student_actor import TemporalStudentActor
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper


FEATURES = ("ascend", "descend", "ramps", "obstacles", "flat")


def trial(checkpoint: Path, feature: str, level: int, seed: int,
          max_seconds: float) -> dict:
  os.environ["G1_PLAY_TERRAIN_LEVEL"] = str(level)
  os.environ["G1_PLAY_TERRAIN_SEED"] = str(seed)
  torch.manual_seed(seed)
  base = (g1_flat_heightmap_env_cfg(play=True) if feature == "flat"
          else rpl_env_cfg(feature, play=True))
  cfg = add_student_observations(base, "corrupted")
  cfg.episode_length_s = max_seconds
  cfg.scene.num_envs = 1
  cfg.seed = seed
  env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
  try:
    wrapped = RslRlVecEnvWrapper(env)
    obs = wrapped.get_observations()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if saved.get("observation_dim") != TemporalStudentActor.OBS_DIM:
      raise ValueError("Expected a five-map student checkpoint")
    policy = TemporalStudentActor(obs, {"actor": ["student"]}, "actor")
    policy.load_state_dict(saved["student"])
    policy.eval()
    status = "timeout"
    steps = 0
    with torch.inference_mode():
      for steps in range(1, round(max_seconds / env.step_dt) + 1):
        obs, _, dones, _ = wrapped.step(policy(obs))
        if bool(dones[0]):
          terms = env.termination_manager
          if bool(terms.get_term("fell_over")[0]):
            status = "fall"
          elif feature != "flat" and bool(terms.get_term("rpl_feature_complete")[0]):
            status = "complete"
          elif feature != "flat" and bool(terms.get_term("lane_bounds")[0]):
            status = "left_lane"
          break
    return {"checkpoint": str(checkpoint), "terrain": feature, "level": level,
            "seed": seed, "status": status, "time_s": round(steps * env.step_dt, 2)}
  finally:
    env.close()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
  parser.add_argument("--terrains", nargs="+", choices=FEATURES, default=list(FEATURES))
  parser.add_argument("--level", type=int, default=9)
  parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
  parser.add_argument("--max-seconds", type=float, default=30.0)
  parser.add_argument("--output", type=Path, default=Path("logs/skill_benchmark.csv"))
  args = parser.parse_args()
  if not 0 <= args.level <= 9 or args.max_seconds <= 0:
    parser.error("Invalid level or trial length")
  if any(not path.is_file() for path in args.checkpoints):
    parser.error("All checkpoints must exist")
  args.output.parent.mkdir(parents=True, exist_ok=True)
  rows = []
  for checkpoint in args.checkpoints:
    for feature in args.terrains:
      for seed in args.seeds:
        result = trial(checkpoint, feature, args.level, seed, args.max_seconds)
        rows.append(result)
        with args.output.open("w", newline="") as file:
          writer = csv.DictWriter(file, fieldnames=rows[0])
          writer.writeheader()
          writer.writerows(rows)
        print(result, flush=True)
  print("Results:", args.output)


if __name__ == "__main__":
  main()
