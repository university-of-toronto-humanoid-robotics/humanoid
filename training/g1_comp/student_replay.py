"""Bounded, CPU-backed action imitation replay with configurable terrain sampling."""

from __future__ import annotations

import math

import torch

from .student_actor import TemporalStudentActor
from .student_distill import FEATURES


class Ring:
  def __init__(self, capacity: int, obs_dim: int = TemporalStudentActor.OBS_DIM):
    if capacity < 1:
      raise ValueError("Replay capacity must be positive")
    self.capacity = capacity
    self.obs_dim = obs_dim
    self.observations = None
    self.actions = None
    self.count = 0
    self.pointer = 0

  def __len__(self):
    return self.count

  def add(self, observations: torch.Tensor, actions: torch.Tensor):
    if observations.ndim != 2 or observations.shape[1] != self.obs_dim:
      raise ValueError(f"Expected {self.obs_dim}-value student observations")
    if actions.shape != (len(observations), 29):
      raise ValueError("Expected matching 29-value teacher actions")
    if not len(observations):
      return
    if self.observations is None:
      self.observations = torch.empty((self.capacity, self.obs_dim), dtype=torch.float16)
      self.actions = torch.empty((self.capacity, 29), dtype=torch.float16)
    observations = observations.detach()[-self.capacity:].to(device="cpu", dtype=torch.float16)
    actions = actions.detach()[-self.capacity:].to(device="cpu", dtype=torch.float16)
    positions = (torch.arange(len(observations)) + self.pointer) % self.capacity
    self.observations[positions] = observations
    self.actions[positions] = actions
    self.pointer = (self.pointer + len(observations)) % self.capacity
    self.count = min(self.capacity, self.count + len(observations))

  def sample(self, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    if not self.count:
      raise ValueError("Cannot sample an empty replay bucket")
    index = torch.randint(self.count, (count,))
    return self.observations[index], self.actions[index]

  def state_dict(self):
    return {"capacity": self.capacity, "count": self.count, "pointer": self.pointer,
            "observations": self.observations[:self.count].clone() if self.count else None,
            "actions": self.actions[:self.count].clone() if self.count else None}

  def load_state_dict(self, state):
    if state["capacity"] != self.capacity:
      raise ValueError("Replay capacity changed across resume")
    self.count, self.pointer = state["count"], state["pointer"]
    if self.count:
      self.observations = torch.empty((self.capacity, self.obs_dim), dtype=torch.float16)
      self.actions = torch.empty((self.capacity, 29), dtype=torch.float16)
      self.observations[:self.count] = state["observations"]
      self.actions[:self.count] = state["actions"]


def _split_count(total: int, buckets: int) -> list[int]:
  counts = [total // buckets] * buckets
  for index in torch.randperm(buckets)[:total % buckets].tolist():
    counts[index] += 1
  return counts


def _weighted_split_count(total: int, weights: list[float]) -> list[int]:
  """Split an integer budget according to proportions, preserving its total."""
  if not weights or any(not math.isfinite(w) or w <= 0 for w in weights):
    raise ValueError("Terrain weights must be positive and finite")
  scale = sum(weights)
  exact = [total * w / scale for w in weights]
  counts = [math.floor(value) for value in exact]
  remainder = total - sum(counts)
  by_fraction = sorted(range(len(weights)), key=lambda i: exact[i] - counts[i], reverse=True)
  for index in by_fraction[:remainder]:
    counts[index] += 1
  return counts


class StudentReplay:
  def __init__(self, per_terrain_capacity: int, features: tuple[str, ...] = FEATURES,
               obs_dim: int = TemporalStudentActor.OBS_DIM):
    self.per_terrain_capacity = per_terrain_capacity
    self.features = features
    self.bc = {feature: [Ring(max(1, per_terrain_capacity // (1 if feature == "flat" else 10)), obs_dim)
                         for _ in range(1 if feature == "flat" else 10)] for feature in features}
    self.dagger = {feature: Ring(per_terrain_capacity, obs_dim) for feature in features}

  def add_bc(self, feature: str, obs: torch.Tensor, actions: torch.Tensor, levels: torch.Tensor):
    for level in range(len(self.bc[feature])):
      mask = levels == level
      if mask.any():
        self.bc[feature][level].add(obs[mask], actions[mask])

  def add_dagger(self, feature: str, obs: torch.Tensor, actions: torch.Tensor):
    self.dagger[feature].add(obs, actions)

  def sample(self, batch_size: int, bc_fraction: float, device: str,
             feature_weights: dict[str, float] | None = None):
    if batch_size < 1 or not 0 <= bc_fraction <= 1:
      raise ValueError("Invalid batch size or BC fraction")
    bc_count = round(batch_size * bc_fraction)
    if bc_fraction == 1:
      bc_count = batch_size
    if feature_weights is None:
      terrain_bc = _split_count(bc_count, len(self.features))
      terrain_dagger = _split_count(batch_size - bc_count, len(self.features))
    else:
      if set(feature_weights) != set(self.features):
        raise ValueError("Terrain weights must name every expert exactly once")
      weights = [feature_weights[feature] for feature in self.features]
      terrain_bc = _weighted_split_count(bc_count, weights)
      terrain_dagger = _weighted_split_count(batch_size - bc_count, weights)
    parts = []
    for i, feature in enumerate(self.features):
      available = [ring for ring in self.bc[feature] if len(ring)]
      if terrain_bc[i]:
        if len(available) != len(self.bc[feature]):
          raise RuntimeError(f"BC replay lacks one or more levels for {feature}")
        for ring, n in zip(available, _split_count(terrain_bc[i], len(available)), strict=True):
          if n:
            parts.append(ring.sample(n))
      if terrain_dagger[i]:
        parts.append(self.dagger[feature].sample(terrain_dagger[i]))
    obs = torch.cat([part[0] for part in parts]).to(device=device, dtype=torch.float32)
    actions = torch.cat([part[1] for part in parts]).to(device=device, dtype=torch.float32)
    order = torch.randperm(len(obs), device=device)
    return obs[order], actions[order]

  def bc_coverage(self):
    return {feature: [len(ring) for ring in self.bc[feature]] for feature in self.features}

  def state_dict(self):
    return {"capacity": self.per_terrain_capacity,
            "bc": {f: [ring.state_dict() for ring in self.bc[f]] for f in self.features},
            "dagger": {f: self.dagger[f].state_dict() for f in self.features}}

  def load_state_dict(self, state, *, include_dagger: bool = True):
    if state["capacity"] != self.per_terrain_capacity:
      raise ValueError("Replay capacity must match the checkpoint")
    if set(state["bc"]) != set(self.features) or set(state["dagger"]) != set(self.features):
      raise ValueError("Replay expert set differs from this run")
    for feature in self.features:
      for ring, saved in zip(self.bc[feature], state["bc"][feature], strict=True):
        ring.load_state_dict(saved)
      if include_dagger:
        self.dagger[feature].load_state_dict(state["dagger"][feature])

  def load_bc_demos(self, state):
    """Import BC examples into this run's capacity without importing its optimizer."""
    if set(state["bc"]) != set(self.features):
      raise ValueError("BC demos expert set differs from this run")
    for feature in self.features:
      for ring, saved in zip(self.bc[feature], state["bc"][feature], strict=True):
        if saved["count"]:
          ring.add(saved["observations"], saved["actions"])
