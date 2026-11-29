"""BC/DAgger trainer variant with 64x64 depth alongside temporal height maps."""

from datetime import datetime
from pathlib import Path

from .student_depth import student_depth_env_cfg
from .student_depth_actor import DepthStudentActor
from .student_trainer import StudentTrainer


class DepthStudentTrainer(StudentTrainer):
  actor_cls = DepthStudentActor
  env_cfg_factory = staticmethod(student_depth_env_cfg)

  def __init__(self, args, stage):
    if args.run_dir is None and args.resume is None:
      args.run_dir = (Path(__file__).resolve().parents[1] / "logs/student_depth_distill" /
                      stage / (datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_" + args.run_name))
    super().__init__(args, stage)
