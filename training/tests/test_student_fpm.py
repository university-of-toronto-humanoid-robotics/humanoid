"""Geometry and label contracts for foothold-gated imitation."""

import sys
import unittest
from pathlib import Path

import torch
from tensordict import TensorDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import _setup  # noqa: E402,F401

from g1_comp.student_fpm_actor import FpmStudentActor, foothold_patches  # noqa: E402
from g1_comp.student_fpm_trainer import future_foothold_labels  # noqa: E402
from evaluation.fpm_patch_viewer import current_foothold_patches  # noqa: E402


class FootholdStudentTest(unittest.TestCase):
  def test_patch_centers_and_boundary(self):
    maps = torch.arange(5 * 33 * 21).reshape(1, 5, 33, 21).float()
    patches = foothold_patches(maps, torch.tensor([[[0., 0.], [1.1, .5]]]))
    self.assertEqual(tuple(patches.shape), (1, 5, 2, 7, 7))
    self.assertEqual(patches[0, 0, 0, 3, 3], maps[0, 0, 10, 10])
    self.assertEqual(patches[0, 0, 1, 3, 3], maps[0, 0, 32, 20])
    self.assertEqual(patches[0, 0, 1, 6, 6], maps[0, 0, 32, 20])

  def test_future_landings_and_reset_mask(self):
    states = torch.zeros(5, 1, 214)
    bases = torch.zeros(5, 1, 2)
    yaws = torch.zeros(5, 1)
    feet = torch.zeros(5, 1, 2, 2)
    events = torch.zeros(5, 1, 2, dtype=torch.bool)
    dones = torch.zeros(5, 1, dtype=torch.bool)
    events[2, 0, 0] = True
    feet[2, 0, 0] = torch.tensor([.2, .1])
    events[4, 0, 1] = True
    feet[4, 0, 1] = torch.tensor([.4, -.1])
    x, labels = future_foothold_labels(states, bases, yaws, feet, events, dones)
    self.assertEqual(len(x), 2)
    torch.testing.assert_close(labels[0], torch.tensor([.2, .1, .4, -.1]))
    dones[2] = True
    x, _ = future_foothold_labels(states, bases, yaws, feet, events, dones)
    self.assertEqual(len(x), 0)

  def test_actor_uses_3694_values_and_outputs_29_actions(self):
    obs = TensorDict({"student": torch.zeros(2, FpmStudentActor.OBS_DIM)}, batch_size=[2])
    actor = FpmStudentActor(obs, {"student": ["student"]}, "student")
    actions = actor(obs)
    self.assertEqual(tuple(actions.shape), (2, 29))
    actions.square().mean().backward()
    self.assertIsNotNone(actor.terrain_encoder[0].weight.grad)
    self.assertIsNone(actor.foothold_predictor.net[-1].weight.grad)

  def test_viewer_patches_match_actor_inputs(self):
    obs = TensorDict({"student": torch.zeros(1, FpmStudentActor.OBS_DIM)}, batch_size=[1])
    actor = FpmStudentActor(obs, {"student": ["student"]}, "student")
    grid = torch.arange(33 * 21).reshape(33, 21).float()
    obs["student"][0, actor.STATE_DIM:actor.STATE_DIM + 33 * 21] = grid.flatten()
    xy, patches, local = current_foothold_patches(actor, obs["student"])
    expected = foothold_patches(grid.reshape(1, 1, 33, 21), torch.from_numpy(xy).reshape(1, 2, 2))
    torch.testing.assert_close(torch.from_numpy(patches), expected[0, 0])
    self.assertEqual(local.shape, (2, 7, 7, 2))
    self.assertAlmostEqual(float(local[0, 3, 3, 0]), 0.0)


if __name__ == "__main__":
  unittest.main()
