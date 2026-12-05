"""Foothold-gated five-map student. Raw maps stay in replay for recropping."""

from __future__ import annotations

import torch
from torch import nn

from .student_actor import TemporalStudentActor


class FootholdPredictor(nn.Module):
  """Predict two future landing XY positions in the pelvis-yaw map frame."""

  def __init__(self):
    super().__init__()
    self.net = nn.Sequential(nn.LayerNorm(214), nn.Linear(214, 128),
                             nn.LeakyReLU(0.1), nn.Linear(128, 128),
                             nn.LayerNorm(128), nn.LeakyReLU(0.1), nn.Linear(128, 4))
    nn.init.zeros_(self.net[-1].weight)
    with torch.no_grad():
      self.net[-1].bias.copy_(torch.tensor([0.0, 0.1, 0.0, -0.1]))

  def forward(self, state):
    return self.net(state)


def foothold_patches(maps: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
  """Nearest 7x7 crops from [B,T,33,21], clamped to the scan boundary.

  The existing scan covers x=-0.5..1.1 and y=-0.5..0.5 at 5 cm resolution.
  Output is [B,T,2,7,7], ordered first and second predicted landing.
  """
  if maps.ndim != 4 or maps.shape[2:] != (33, 21) or xy.shape != (len(maps), 2, 2):
    raise ValueError("Expected 33x21 maps and two XY predictions per robot")
  xy = xy.detach()
  x = ((xy[..., 0] + 0.5) / 0.05).round().long()
  y = ((xy[..., 1] + 0.5) / 0.05).round().long()
  delta = torch.arange(-3, 4, device=maps.device)
  row = (x[..., None, None] + delta[None, None, :, None]).clamp(0, 32)
  col = (y[..., None, None] + delta[None, None, None, :]).clamp(0, 20)
  row = row.expand(-1, -1, 7, 7)
  col = col.expand(-1, -1, 7, 7)
  count = maps.shape[1]
  indices = (row * 21 + col).reshape(len(maps), 1, -1).expand(-1, count, -1)
  return maps.reshape(len(maps), count, -1).gather(2, indices).reshape(-1, count, 2, 7, 7)


class FpmStudentActor(TemporalStudentActor):
  """Same 29 actions and state as the temporal student, with local map patches."""

  OBS_DIM = TemporalStudentActor.OBS_DIM + 5 * 3

  def __init__(self, obs, obs_groups, obs_set, output_dim=29, **kwargs):
    super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
    self.foothold_predictor = FootholdPredictor()
    self.foothold_predictor.requires_grad_(False)
    # Each token contains both local crops and their predicted XY coordinates.
    self.terrain_encoder = nn.Sequential(nn.Linear(2 * 49 + 4, 128), nn.ReLU(),
                                          nn.Linear(128, 128), nn.ReLU())

  def get_latent(self, obs, masks=None, hidden_state=None):
    del masks, hidden_state
    values = obs[self.obs_groups[0]]
    state = self.obs_normalizer(values[:, :self.STATE_DIM])
    raw_state = values[:, :self.STATE_DIM]
    with torch.no_grad():
      xy = self.foothold_predictor(raw_state).reshape(-1, 2, 2)
    maps = values[:, self.STATE_DIM:self.STATE_DIM + self.MAP_DIM].reshape(-1, 5, 33, 21)
    poses = values[:, self.STATE_DIM + self.MAP_DIM:].reshape(-1, 5, 3)
    shift = poses[..., :2]
    angle = poses[..., 2]
    target = xy[:, None, :, :] - shift[:, :, None, :]
    c, s = angle.cos()[:, :, None], angle.sin()[:, :, None]
    historical_xy = torch.stack((c * target[..., 0] + s * target[..., 1],
                                 -s * target[..., 0] + c * target[..., 1]), dim=-1)
    patches = foothold_patches(maps.flatten(0, 1).unsqueeze(1),
                               historical_xy.flatten(0, 1)).reshape(-1, 5, 2, 7, 7).flatten(2)
    locations = xy.flatten(1)[:, None, :].expand(-1, 5, -1)
    tokens = self.terrain_encoder(torch.cat((locations, patches), dim=-1))
    contextual = self.map_transformer(tokens + self.map_positions)
    terrain = self.map_projection(contextual.flatten(1))
    return torch.cat((state, terrain), dim=-1)
