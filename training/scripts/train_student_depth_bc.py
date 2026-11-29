"""BC warm-up of the depth and five-map student using expert rollouts."""

import argparse

import _setup  # noqa: F401
from g1_comp.student_depth_trainer import DepthStudentTrainer
from g1_comp.student_trainer import add_common_args


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  add_common_args(parser)
  parser.set_defaults(replay_capacity=8000)
  DepthStudentTrainer(parser.parse_args(), "bc").train()


if __name__ == "__main__":
  main()
