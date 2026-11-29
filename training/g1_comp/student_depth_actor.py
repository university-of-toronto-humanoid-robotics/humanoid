"""Temporal height-map student with an additional single-frame depth encoder."""

import torch
from torch import nn

from .student_actor import TemporalStudentActor
from .student_depth import DEPTH_SIZE


class DepthStudentActor(TemporalStudentActor):
  DEPTH_DIM = DEPTH_SIZE * DEPTH_SIZE
  OBS_DIM = TemporalStudentActor.OBS_DIM + DEPTH_DIM

  def _get_latent_dim(self) -> int:
    return self.STATE_DIM + 256

  def __init__(self, obs, obs_groups, obs_set, output_dim=29, **kwargs):
    super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
    channels = (1, 16, 32, 64, 128)
    layers = []
    for source, target in zip(channels[:-1], channels[1:], strict=True):
      layers += [nn.Conv2d(source, target, 3, stride=2, padding=1),
                 nn.GroupNorm(8, target), nn.SiLU()]
    self.depth_encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((3, 3)),
                                       nn.Flatten(), nn.Linear(128 * 3 * 3, 128), nn.SiLU())

  def get_latent(self, obs, masks=None, hidden_state=None):
    del masks, hidden_state
    values = obs[self.obs_groups[0]]
    state = self.obs_normalizer(values[:, :self.STATE_DIM])
    maps = values[:, self.STATE_DIM:self.STATE_DIM + self.MAP_DIM]
    maps = maps.reshape(-1, self.MAP_COUNT, 1, 33, 21)
    tokens = self.terrain_encoder(maps.flatten(0, 1)).reshape(-1, self.MAP_COUNT, 128)
    terrain = self.map_projection(self.map_transformer(tokens + self.map_positions).flatten(1))
    depth = values[:, -self.DEPTH_DIM:].reshape(-1, 1, DEPTH_SIZE, DEPTH_SIZE)
    return torch.cat((state, terrain, self.depth_encoder(depth)), dim=-1)
