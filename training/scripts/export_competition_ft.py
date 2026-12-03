"""Convert an intermediate Competition-FT PPO checkpoint for route evaluation."""

import argparse
from pathlib import Path

from train_competition_ft import export_student


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("checkpoint", type=Path, help="RSL-RL model_<iteration>.pt")
  parser.add_argument("--output", type=Path, help="Default: student_<iteration>.pt beside input")
  args = parser.parse_args()
  if not args.checkpoint.is_file():
    parser.error(f"Checkpoint not found: {args.checkpoint}")
  target = args.output or args.checkpoint.with_name(args.checkpoint.name.replace("model_", "student_", 1))
  export_student(args.checkpoint, target)
  print(target)


if __name__ == "__main__":
  main()
