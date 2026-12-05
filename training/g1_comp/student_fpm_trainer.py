"""Independent BC/DAgger trainer with a periodically refit foothold predictor."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import torch
from torch.nn import functional as F
from tensordict import TensorDict

from .student_fpm_actor import FpmStudentActor
from .student_fpm_map import FpmHeightMap
from .student_trainer import (StudentTrainer, _save_atomic, dagger_label_schedule,
                              rollout_step_counts)
from .student_distill import student_env_cfg


def fpm_env_cfg(feature, *, stage, num_envs, resume_levels=None):
  cfg = student_env_cfg(feature, stage=stage, num_envs=num_envs, resume_levels=resume_levels)
  cfg.observations["student"].terms["height_scan"].func = FpmHeightMap
  cfg.observations["student"].terms["height_scan"].clip = None
  return cfg


def future_foothold_labels(states, bases, yaws, feet, events, dones):
  """Label the next two touchdown locations in each state's pelvis-yaw frame."""
  steps, count = events.shape[:2]
  next_one = torch.full((count, 2), float("nan"), device=feet.device)
  next_two = next_one.clone()
  outputs = []
  for t in range(steps - 1, -1, -1):
    # A landing after a reset must never label a state in the prior episode.
    next_one[dones[t]] = float("nan")
    next_two[dones[t]] = float("nan")
    offset = torch.stack((next_one, next_two), dim=1) - bases[t, :, None, :]
    c, s = yaws[t].cos()[:, None], yaws[t].sin()[:, None]
    local = torch.stack((c * offset[..., 0] + s * offset[..., 1],
                         -s * offset[..., 0] + c * offset[..., 1]), dim=-1)
    outputs.append(local)
    for foot in range(2):
      hit = events[t, :, foot]
      next_two[hit] = next_one[hit]
      next_one[hit] = feet[t, hit, foot]
  targets = torch.stack(outputs[::-1])
  valid = torch.isfinite(targets).all(dim=(-1, -2))
  return states[valid], targets[valid].reshape(-1, 4)


class FpmStudentTrainer(StudentTrainer):
  actor_cls = FpmStudentActor
  env_cfg_factory = staticmethod(fpm_env_cfg)

  def __init__(self, args, stage):
    for path in (args.resume, getattr(args, "bc_checkpoint", None),
                 getattr(args, "student_checkpoint", None)):
      if path:
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if saved.get("student_kind") != "foothold-patches-v1":
          raise ValueError(f"Expected a foothold student checkpoint: {path}")
    if args.run_dir is None and args.resume is None:
      args.run_dir = (Path(__file__).resolve().parents[1] / "logs/student_fpm" / stage /
                      (datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_" + args.run_name))
    super().__init__(args, stage)
    self.fpm_optimizer = torch.optim.Adam(self.student.foothold_predictor.parameters(), lr=1e-3)
    self.fpm_states = torch.empty((0, 214), dtype=torch.float16)
    self.fpm_targets = torch.empty((0, 4), dtype=torch.float16)
    if self.saved:
      self.fpm_optimizer.load_state_dict(self.saved["fpm_optimizer"])
      self.fpm_states = self.saved["fpm_states"]
      self.fpm_targets = self.saved["fpm_targets"]
    elif stage == "dagger" and args.init_mode != "scratch":
      source_path = (args.student_checkpoint if args.init_mode == "student-weights"
                     else args.bc_checkpoint)
      source = torch.load(source_path, map_location="cpu", weights_only=False)
      self.fpm_states = source["fpm_states"][-50000:]
      self.fpm_targets = source["fpm_targets"][-50000:]

  def _fit_predictor(self):
    if not len(self.fpm_states):
      return float("nan")
    model = self.student.foothold_predictor
    model.requires_grad_(True)
    model.train()
    total = 0.0
    batches = 0
    # One pass through recent actual landings; the actor keeps the same model.
    for indices in torch.randperm(len(self.fpm_states)).split(1024):
      x = self.fpm_states[indices].to(self.device, dtype=torch.float32)
      y = self.fpm_targets[indices].to(self.device, dtype=torch.float32)
      loss = F.huber_loss(model(x), y, delta=0.01)
      self.fpm_optimizer.zero_grad(set_to_none=True)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
      self.fpm_optimizer.step()
      total += float(loss.detach())
      batches += 1
    model.requires_grad_(False)
    model.eval()
    return total / batches

  def collect(self, update=1):
    stats = {}
    weights = self.exposure_weights(update)
    steps_by_feature = (rollout_step_counts(self.args.rollout_steps, tuple(self.pools), weights)
                        if self.stage == "dagger" else
                        {f: self.args.rollout_steps for f in self.pools})
    for feature, pool in self.pools.items():
      observed, labeled, levels = [], [], []
      trajectory = {k: [] for k in ("states", "bases", "yaws", "feet", "events", "dones")}
      label_schedule = ({} if self.stage == "bc" else dagger_label_schedule(
        steps_by_feature[feature], pool.env.num_envs, self.args.replay_capacity,
        round(self.args.replay_capacity / 8 * len(self.pools) * weights[feature])))
      robot = pool.env.unwrapped.scene["robot"]
      names = list(robot.body_names)
      pelvis_id = names.index("pelvis")
      foot_ids = [names.index("left_ankle_roll_link"), names.index("right_ankle_roll_link")]
      contact = pool.env.unwrapped.scene["feet_ground_contact"]
      previous_contact = contact.data.found.bool().clone()
      completions = falls = resets = 0
      with torch.inference_mode():
        for step in range(steps_by_feature[feature]):
          source = pool.obs["student"]
          action = pool.teacher(pool.obs) if self.stage == "bc" else self.student(pool.obs)
          if self.stage == "bc":
            observed.append(source.detach().clone())
            labeled.append(action.detach().clone())
            levels.append(pool.levels().detach().clone())
          elif step in label_schedule:
            selected = torch.randperm(pool.env.num_envs, device=self.device)[:label_schedule[step]]
            observed.append(source[selected].detach().clone())
            labeled.append(pool.teacher(pool.obs[selected]).detach().clone())
          pose = robot.data.body_link_pose_w[:, pelvis_id]
          q = pose[:, 3:]
          yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]),
                            1 - 2 * (q[:, 2].square() + q[:, 3].square()))
          found = contact.data.found.bool()
          for key, value in (("states", source[:, :214]), ("bases", pose[:, :2]),
                             ("yaws", yaw), ("feet", robot.data.body_link_pos_w[:, foot_ids, :2]),
                             ("events", found & ~previous_contact)):
            trajectory[key].append(value.detach().clone())
          previous_contact = found.clone()
          pool.obs, _, done, _ = pool.env.step(action)
          trajectory["dones"].append(done.bool().clone())
          previous_contact[done] = True
          self.student.update_normalization(TensorDict({"student": source}, batch_size=[len(source)]))
          term = pool.env.unwrapped.termination_manager
          success_term = "time_out" if feature == "flat" else "rpl_feature_complete"
          completions += int(term.get_term(success_term).sum())
          falls += int(term.get_term("fell_over").sum())
          resets += int(done.sum())
      observations = torch.cat(observed)
      actions = torch.cat(labeled)
      if self.stage == "bc":
        self.replay.add_bc(feature, observations, actions, torch.cat(levels))
      else:
        self.replay.add_dagger(feature, observations, actions)
      x, y = future_foothold_labels(*(torch.stack(trajectory[k]) for k in trajectory))
      # Bound host-memory use, while retaining a mixture of recent terrains.
      if len(x) > 4000:
        ids = torch.randperm(len(x), device=x.device)[:4000]
        x, y = x[ids], y[ids]
      self.fpm_states = torch.cat((self.fpm_states, x.cpu().to(torch.float16)))[-50000:]
      self.fpm_targets = torch.cat((self.fpm_targets, y.cpu().to(torch.float16)))[-50000:]
      stats.update({f"{feature}/resets": resets, f"{feature}/rollout_steps": steps_by_feature[feature],
                    f"{feature}/labelled_examples": len(observations), f"{feature}/fpm_labels": len(x),
                    f"exposure/{feature}": weights[feature], f"{feature}/successes": completions,
                    f"{feature}/falls": falls, f"{feature}/mean_level": float(pool.levels().float().mean()),
                    f"{feature}/max_level": int(pool.levels().max()),
                    f"{feature}/success_rate": completions / max(resets, 1)})
      if self.stage == "bc":
        stats[f"{feature}/min_bc_samples_per_level"] = min(self.replay.bc_coverage()[feature])
    if update == 1 or update % self.args.fpm_refit_every == 0:
      stats["fpm/huber"] = self._fit_predictor()
    stats["fpm/replay_size"] = len(self.fpm_states)
    return stats

  def save(self, update):
    super().save(update)
    path = self.run_dir / "checkpoints" / f"student_{update}.pt"
    state = torch.load(path, map_location="cpu", weights_only=False)
    state.update({"student_kind": "foothold-patches-v1", "fpm_optimizer": self.fpm_optimizer.state_dict(),
                  "fpm_states": self.fpm_states, "fpm_targets": self.fpm_targets,
                  "fpm_refit_every": self.args.fpm_refit_every})
    _save_atomic(path, state)
