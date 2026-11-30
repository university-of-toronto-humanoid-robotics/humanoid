"""Measure the first supine recovery attempt in each simulated world."""

import argparse
from dataclasses import asdict
from pathlib import Path

import _setup  # noqa: F401
import torch
from g1_comp.recovery import TASK_ID
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls


@torch.inference_mode()
def evaluate(env, policy):
  base = env.unwrapped
  observations = env.get_observations()
  finished = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  successes = torch.zeros_like(finished)
  returns = torch.zeros(env.num_envs, device=env.device)
  durations = torch.zeros_like(returns)
  for _ in range(base.max_episode_length):
    observations, rewards, dones, _ = env.step(policy(observations))
    active = ~finished
    returns += torch.where(active, rewards, 0.0)
    durations += active * base.step_dt
    successes |= active & base.termination_manager.get_term("success")
    finished |= dones.bool()
    if finished.all():
      break

  if not finished.all():
    raise RuntimeError("Some first attempts did not reach success or timeout")
  wins = int(successes.sum().item())
  print(f"Success: {wins}/{env.num_envs} ({100 * wins / env.num_envs:.1f}%)")
  print(f"Timeouts: {env.num_envs - wins}")
  print(f"Mean episode return: {returns.mean().item():.3f}")
  if wins:
    print(f"Mean time to stable stand: {durations[successes].mean().item():.2f} s")
  else:
    print("Mean time to stable stand: unavailable (zero successes)")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  modes = parser.add_mutually_exclusive_group(required=True)
  modes.add_argument("--checkpoint", type=Path)
  modes.add_argument("--zero-action", action="store_true", help="evaluate the default joint targets")
  parser.add_argument("--num-envs", type=int, default=32)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  args = parser.parse_args()
  if args.num_envs < 1 or args.seed < 0:
    parser.error("--num-envs must be positive and --seed must be nonnegative")
  if args.checkpoint and not args.checkpoint.is_file():
    parser.error(f"checkpoint does not exist: {args.checkpoint}")

  cfg = load_env_cfg(TASK_ID, play=True)
  cfg.scene.num_envs = args.num_envs
  cfg.seed = args.seed
  agent = load_rl_cfg(TASK_ID)
  base = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  try:
    env = RslRlVecEnvWrapper(base, clip_actions=agent.clip_actions)
    if args.checkpoint:
      runner = load_runner_cls(TASK_ID)(env, asdict(agent), device=args.device)
      runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True, map_location=args.device)
      policy = runner.get_inference_policy(device=args.device)
    else:
      zeros = torch.zeros((env.num_envs, env.num_actions), device=env.device)

      def policy(_observations):
        return zeros

    evaluate(env, policy)
  finally:
    base.close()


if __name__ == "__main__":
  main()
