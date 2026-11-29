"""DAgger train the depth and five-map student from scratch or BC weights."""

import argparse
from pathlib import Path

import _setup  # noqa: F401
from g1_comp.student_depth_trainer import DepthStudentTrainer
from g1_comp.student_trainer import add_common_args


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  add_common_args(parser)
  parser.set_defaults(replay_capacity=8000)
  parser.add_argument("--init-mode", choices=("bc-with-demos", "bc-weights", "student-weights", "scratch"))
  parser.add_argument("--bc-checkpoint", type=Path)
  parser.add_argument("--student-checkpoint", type=Path)
  parser.add_argument("--bc-demo-checkpoint", type=Path)
  DepthStudentTrainer(parser.parse_args(), "dagger").train()


if __name__ == "__main__":
  main()
