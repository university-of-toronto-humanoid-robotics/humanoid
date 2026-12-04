"""PPO transfer helpers for the distilled course actor."""

from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F
from mjlab.rl import MjlabOnPolicyRunner
from rsl_rl.algorithms import PPO

from .student_actor import TemporalStudentActor
from .student_distill import FEATURES_FIVE
from .student_replay import StudentReplay
from .student_mapping.observation import StudentMapCfg


class CoursePPO(PPO):
  """Warm the new critic before PPO moves the distilled actor.

  Optional supervised updates revisit balanced, previously collected DAgger
  examples. They use the saved teacher actions and do not alter the PPO rollout.
  """

  def configure_transfer(self, *, critic_warmup: int = 0,
                         rehearsal_demos: Path | None = None,
                         rehearsal_weight: float = 0.1,
                         rehearsal_batch: int = 512) -> None:
    if critic_warmup < 0 or rehearsal_weight < 0 or rehearsal_batch < 1:
      raise ValueError("Invalid course transfer settings")
    self.warmup_remaining = critic_warmup
    self.actor.freeze_normalization = True
    self.rehearsal_weight = rehearsal_weight
    self.rehearsal_batch = rehearsal_batch
    self.rehearsal_path = str(rehearsal_demos) if rehearsal_demos else None
    self.rehearsal = None
    if rehearsal_demos:
      saved = torch.load(rehearsal_demos, map_location="cpu", weights_only=False)
      if (saved.get("profile") != "five" or saved.get("stage") != "dagger" or
          set(saved["replay"]["dagger"]) != set(FEATURES_FIVE)):
        raise ValueError("Expected five-expert DAgger demos for course rehearsal")
      replay = saved["replay"]
      self.rehearsal = StudentReplay(replay["capacity"], FEATURES_FIVE,
                                     TemporalStudentActor.OBS_DIM)
      self.rehearsal.load_state_dict(replay)
      if any(len(self.rehearsal.dagger[name]) == 0 for name in FEATURES_FIVE):
        raise ValueError("DAgger demos must contain all five isolated terrains")
      print(f"[INFO] Balanced rehearsal from {rehearsal_demos}", flush=True)

  def update(self) -> dict[str, float]:
    warming = getattr(self, "warmup_remaining", 0) > 0
    if warming:
      self.actor.requires_grad_(False)
    losses = super().update()
    if warming:
      self.warmup_remaining -= 1
      self.actor.requires_grad_(True)
      losses["critic_warmup_remaining"] = float(self.warmup_remaining)
      return losses
    if getattr(self, "rehearsal", None) is not None and self.rehearsal_weight > 0:
      observations, targets = self.rehearsal.sample(
        self.rehearsal_batch, 0.0, str(self.device))
      predicted = self.actor({"student": observations})
      rehearsal_loss = F.mse_loss(predicted, targets)
      self.optimizer.zero_grad()
      (self.rehearsal_weight * rehearsal_loss).backward()
      torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
      self.optimizer.step()
      losses["rehearsal_mse"] = rehearsal_loss.item()
    return losses

  def save(self) -> dict:
    state = super().save()
    state["course_transfer"] = {
      "warmup_remaining": getattr(self, "warmup_remaining", 0),
      "rehearsal_path": getattr(self, "rehearsal_path", None),
      "rehearsal_weight": getattr(self, "rehearsal_weight", 0.0),
      "rehearsal_batch": getattr(self, "rehearsal_batch", 512),
    }
    return state

  def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
    result = super().load(loaded_dict, load_cfg, strict)
    self.warmup_remaining = loaded_dict.get("course_transfer", {}).get("warmup_remaining", 0)
    self.actor.freeze_normalization = True
    return result


class CourseRunner(MjlabOnPolicyRunner):
  """Persist route curriculum along with PPO and the environment clock."""

  def save(self, path: str, infos=None) -> None:
    route = self.env.unwrapped.command_manager.get_term("twist")
    infos = {**(infos or {}), "route_curriculum": route.curriculum_state()}
    if hasattr(self.env, "curriculum_state"):
      infos["terrain_mix"] = self.env.curriculum_state()
    super().save(path, infos)
    weights = {name: value.detach().cpu() for name, value in self.alg.actor.state_dict().items()
               if not name.startswith("distribution.")}
    output = Path(path).with_name(Path(path).name.replace("model_", "student_", 1))
    torch.save({"student": weights, "observation_dim": TemporalStudentActor.OBS_DIM,
                "map_config": asdict(StudentMapCfg()), "stage": "course-ppo",
                "ppo_iteration": self.current_learning_iteration}, output)

  def load(self, path: str, load_cfg=None, strict=True, map_location=None):
    infos = super().load(path, load_cfg, strict, map_location)
    if infos and "route_curriculum" in infos:
      self.env.unwrapped.command_manager.get_term("twist").restore_curriculum(
        infos["route_curriculum"])
    if infos and "terrain_mix" in infos:
      if not hasattr(self.env, "restore_curriculum"):
        raise ValueError("A mixed-terrain PPO checkpoint requires --terrain-mix mixed")
      self.env.restore_curriculum(infos["terrain_mix"])
    return infos
