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
from g1_comp.course_ft_mixed import EXPERTS, MixedCourseVecEnv, split_env_counts
from g1_comp.student_actor import TemporalStudentActor
from g1_comp.student_mapping.observation import StudentMapCfg
from g1_comp.env_cfgs import g1_flat_heightmap_env_cfg
from g1_comp.rpl import rpl_env_cfg
from evaluation.student_course import add_student_observations
from evaluation.route import build_paths, load_route, CourseMap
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
  parser.add_argument("--terrain-mix", choices=("course", "mixed"), default="course",
                      help="mixed: 50%% course and 10%% each of five expert terrains")
  parser.add_argument("--iterations", type=int, default=500,
                      help="Additional PPO iterations when resuming")
  parser.add_argument("--rollout-steps", type=int, default=24)
  parser.add_argument("--mini-batches", type=int, default=4)
  parser.add_argument("--save-every", type=int, default=100)
  parser.add_argument("--segment-length", type=float, default=2.5,
                      help="First curriculum stage in metres (default 2.5)")
  parser.add_argument("--segment-lengths", type=str,
                      help="Comma-separated curriculum distances, ending in 'full'; "
                           "for example 2.5,5,8,full")
  parser.add_argument("--critic-warmup", type=int, default=25,
                      help="Initial PPO updates with the actor frozen (new student runs)")
  parser.add_argument("--rehearsal-demos", type=Path,
                      help="Optional five-expert DAgger demos_*.pt to retain isolated skills")
  parser.add_argument("--rehearsal-weight", type=float, default=0.1)
  parser.add_argument("--rehearsal-batch", type=int, default=512)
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
  if args.critic_warmup < 0 or args.rehearsal_weight < 0 or args.rehearsal_batch < 1:
    parser.error("Invalid critic warmup or rehearsal setting")
  route_length = build_paths(load_route(), CourseMap.load())[0].length
  if args.segment_lengths:
    try:
      lengths = tuple(route_length if part.strip() == "full" else float(part)
                      for part in args.segment_lengths.split(","))
    except ValueError as exc:
      parser.error(f"Invalid --segment-lengths: {exc}")
  else:
    lengths = (args.segment_length, args.segment_length * 2,
               args.segment_length * 3.2, route_length)
  if (not lengths or lengths[-1] != route_length or
      any(not 0 < value <= route_length for value in lengths) or
      tuple(sorted(set(lengths))) != lengths):
    parser.error("Curriculum lengths must increase and end in 'full'")
  if args.rehearsal_demos and not args.rehearsal_demos.is_file():
    parser.error(f"Rehearsal demos not found: {args.rehearsal_demos}")
  if args.terrain_mix == "mixed":
    try:
      counts = split_env_counts(args.num_envs)
    except ValueError as exc:
      parser.error(str(exc))
  else:
    counts = {"course": args.num_envs}
  if args.resume_ppo:
    previous = torch.load(args.resume_ppo, map_location="cpu", weights_only=False)
    saved_mix = "mixed" if "terrain_mix" in (previous.get("infos") or {}) else "course"
    if saved_mix != args.terrain_mix:
      parser.error(f"PPO checkpoint uses {saved_mix} terrain mix; requested {args.terrain_mix}")
    if (saved_mix == "mixed" and
        set(previous["infos"]["terrain_mix"]) != set(EXPERTS)):
      parser.error("This mixed PPO checkpoint has a different expert terrain set")

  cfg = course_ft_env_cfg(num_envs=counts["course"], segment_lengths=lengths)
  agent = course_ft_runner_cfg()
  if args.terrain_mix == "mixed":
    # The existing critic groups differ among tasks. The same student input
    # works everywhere and leaves the shared actor/checkpoint layout intact.
    agent.obs_groups["critic"] = ("student",)
  agent.num_steps_per_env = args.rollout_steps
  agent.algorithm.num_mini_batches = args.mini_batches
  agent.save_interval = args.save_every
  agent.logger = args.logger
  agent.wandb_project = args.wandb_project
  agent.run_name = args.run_name
  stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  run_dir = Path("logs/rsl_rl/competition_ft") / f"{stamp}_{args.run_name}"
  run_dir.mkdir(parents=True, exist_ok=False)
  parts = {}
  try:
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    parts["course"] = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    for feature in EXPERTS if args.terrain_mix == "mixed" else ():
      base = (g1_flat_heightmap_env_cfg() if feature == "flat"
              else rpl_env_cfg(feature))
      expert_cfg = add_student_observations(base, "corrupted")
      expert_cfg.scene.num_envs = counts[feature]
      expert_env = ManagerBasedRlEnv(cfg=expert_cfg, device=args.device)
      parts[feature] = RslRlVecEnvWrapper(expert_env, clip_actions=agent.clip_actions)
    wrapped = (MixedCourseVecEnv(parts) if args.terrain_mix == "mixed"
               else parts["course"])
    obs = wrapped.get_observations()
    if obs["student"].shape[-1] != TemporalStudentActor.OBS_DIM or wrapped.num_actions != 29:
      raise ValueError("Competition-FT observation/action contract changed")
    runner = load_runner_cls(TASK)(wrapped, asdict(agent), str(run_dir), args.device)
    if args.init_student:
      load_student_actor(runner, args.init_student)
      runner.alg.configure_transfer(
        critic_warmup=args.critic_warmup,
        rehearsal_demos=args.rehearsal_demos,
        rehearsal_weight=args.rehearsal_weight,
        rehearsal_batch=args.rehearsal_batch,
      )
    else:
      transfer = previous.get("course_transfer", {})
      demos = args.rehearsal_demos or (Path(transfer["rehearsal_path"])
                                        if transfer.get("rehearsal_path") else None)
      if demos and not demos.is_file():
        parser.error(f"Previous rehearsal file missing: {demos}")
      runner.load(str(args.resume_ppo), map_location=args.device)
      runner.alg.configure_transfer(
        critic_warmup=transfer.get("warmup_remaining", 0),
        rehearsal_demos=demos,
        rehearsal_weight=transfer.get("rehearsal_weight", args.rehearsal_weight),
        rehearsal_batch=transfer.get("rehearsal_batch", args.rehearsal_batch),
      )
      runner.current_learning_iteration += 1  # saved model_N is after update N
      command = env.command_manager.get_term("twist")
      command.active_episode[:] = False
      wrapped.reset()  # respawn using the restored route curriculum
    print(f"[INFO] Training mix: {counts}; course curriculum: {lengths}; initial actor-frozen updates: "
          f"{runner.alg.warmup_remaining}; rehearsal: {runner.alg.rehearsal_path}", flush=True)
    runner.learn(args.iterations)
    final = run_dir / f"model_{runner.current_learning_iteration}.pt"
    export_student(final, run_dir / f"student_{runner.current_learning_iteration}.pt")
    print(f"[INFO] PPO: {final}\n[INFO] Route evaluator: {run_dir / f'student_{runner.current_learning_iteration}.pt'}")
  finally:
    for part in parts.values():
      part.close()


if __name__ == "__main__":
  main()
