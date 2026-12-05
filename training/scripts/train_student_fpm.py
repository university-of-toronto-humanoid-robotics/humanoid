"""Train a fresh foothold-gated student by BC or DAgger on expert terrains."""

import argparse
from pathlib import Path

import _setup  # noqa: F401
from g1_comp.student_trainer import add_common_args
from g1_comp.student_fpm_trainer import FpmStudentTrainer


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  add_common_args(parser)
  parser.add_argument("--stage", choices=("bc", "dagger"), required=True)
  parser.add_argument("--fpm-refit-every", type=int, default=50)
  parser.add_argument("--init-mode", choices=("bc-with-demos", "bc-weights", "student-weights", "scratch"))
  parser.add_argument("--bc-checkpoint", type=Path)
  parser.add_argument("--bc-demo-checkpoint", type=Path)
  parser.add_argument("--student-checkpoint", type=Path)
  args = parser.parse_args()
  if args.fpm_refit_every < 1:
    parser.error("--fpm-refit-every must be positive")
  FpmStudentTrainer(args, args.stage).train()


if __name__ == "__main__":
  main()
