"""PPO fine-tune a five-map student on route segments of the competition course.

Run from training/ after activating the native mjlab environment, or on a CUDA
runtime with the existing training requirements installed.  This script loads a
BC/DAgger student actor into a stochastic RSL-RL PPO policy and creates a new
critic.  PPO checkpoints can subsequently be resumed with --resume-ppo.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch

import _setup  # noqa: F401
from g1_comp.course_ft import TASK, course_ft_env_cfg, course_ft_runner_cfg
from g1_comp.student_actor import TemporalStudentActor
from g1_comp.student_mapping.observation import StudentMapCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_runner_cls


def load_student_actor(runner, path: Path) -> None:
  source = torch.load(path, map_location="cpu", weights_only=False)
  if (source.get("observation_dim") != TemporalStudentActor.OBS_DIM or
      source.get("map_config") != asdict(StudentMapCfg()) or
      source.get("stage") not in ("bc", "dagger")):
    raise ValueError("Expected a matching five-map BC/DAgger student checkpoint")
  actor = runner.alg.get_policy()
  missing, unexpected = actor.load_state_dict(source["student"], strict=False)
  if unexpected or not missing or any(not k.startswith("distribution.") for k in missing):
    raise ValueError(f"Student actor mismatch: missing={missing}, unexpected={unexpected}")
  print(f"[INFO] Loaded five-map student from {path}; initialized PPO exploration and a new critic.")


def export_student(ppo_path: Path, destination: Path) -> None:
  """Export a PPO actor for the existing student route evaluator."""
  ppo = torch.load(ppo_path, map_location="cpu", weights_only=False)
  weights = {key: value for key, value in ppo["actor_state_dict"].items()
             if not key.startswith("distribution.")}
  destination.parent.mkdir(parents=True, exist_ok=True)
  torch.save({"student": weights, "observation_dim": TemporalStudentActor.OBS_DIM,
              "map_config": asdict(StudentMapCfg()), "stage": "course-ppo",
              "ppo_iteration": ppo["iter"]}, destination)


def main():
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  source = parser.add_mutually_exclusive_group(required=True)
  source.add_argument("--init-student", type=Path)
  source.add_argument("--resume-ppo", type=Path)
  parser.add_argument("--num-envs", type=int, default=256)
  parser.add_argument("--iterations", type=int, default=500,
                      help="Additional PPO iterations when resuming")
  parser.add_argument("--rollout-steps", type=int, default=24)
  parser.add_argument("--mini-batches", type=int, default=4)
  parser.add_argument("--save-every", type=int, default=100)
  parser.add_argument("--segment-length", type=float, default=2.5,
                      help="Minimum arc length to the next target waypoint in metres")
  parser.add_argument("--run-name", default="course_ft")
  parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  parser.add_argument("--logger", choices=("tensorboard", "wandb"), default="tensorboard")
  parser.add_argument("--wandb-project", default="humanoid-competition-ft")
  args = parser.parse_args()
  for key in ("num_envs", "iterations", "rollout_steps", "mini_batches", "save_every"):
    if getattr(args, key) < 1:
      parser.error(f"--{key.replace('_', '-')} must be positive")
  path = args.init_student or args.resume_ppo
  if not path.is_file():
    parser.error(f"Checkpoint not found: {path}")
  if args.device.startswith("cuda") and not torch.cuda.is_available():
    parser.error("CUDA device requested but PyTorch cannot see a GPU")
  if args.segment_length <= 0:
    parser.error("--segment-length must be positive")

  cfg = course_ft_env_cfg(num_envs=args.num_envs, segment_length=args.segment_length)
  agent = course_ft_runner_cfg()
  agent.num_steps_per_env = args.rollout_steps
  agent.algorithm.num_mini_batches = args.mini_batches
  agent.save_interval = args.save_every
  agent.logger = args.logger
  agent.wandb_project = args.wandb_project
  agent.run_name = args.run_name
  stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  run_dir = Path("logs/rsl_rl/competition_ft") / f"{stamp}_{args.run_name}"
  run_dir.mkdir(parents=True, exist_ok=False)
  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  try:
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    obs = wrapped.get_observations()
    if obs["student"].shape[-1] != TemporalStudentActor.OBS_DIM or wrapped.num_actions != 29:
      raise ValueError("Competition-FT observation/action contract changed")
    runner = load_runner_cls(TASK)(wrapped, asdict(agent), str(run_dir), args.device)
    if args.init_student:
      load_student_actor(runner, args.init_student)
    else:
      runner.load(str(args.resume_ppo), map_location=args.device)
      runner.current_learning_iteration += 1  # saved model_N is after update N
    runner.learn(args.iterations)
    final = run_dir / f"model_{runner.current_learning_iteration}.pt"
    export_student(final, run_dir / f"student_{runner.current_learning_iteration}.pt")
    print(f"[INFO] PPO: {final}\n[INFO] Route evaluator: {run_dir / f'student_{runner.current_learning_iteration}.pt'}")
  finally:
    env.close()


if __name__ == "__main__":
  main()
