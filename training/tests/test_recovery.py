"""Recovery regression tests. Run from training/ with the pinned MJLab stack."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import _setup  # noqa: E402,F401
import torch  # noqa: E402
from g1_comp import recovery  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg  # noqa: E402


class RecoveryTermsTest(unittest.TestCase):
  def setUp(self):
    self.robot = SimpleNamespace(
      root_link_pos_w=torch.tensor([[0.0, 0.0, recovery.RESET_HEIGHT], [0.0, 0.0, 0.8]]),
      projected_gravity_b=torch.tensor([[-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]),
      body_link_quat_w=torch.tensor([[[0.7071, 0.0, -0.7071, 0.0]], [[1.0, 0.0, 0.0, 0.0]]]),
      root_link_lin_vel_b=torch.zeros(2, 3),
      root_link_ang_vel_b=torch.zeros(2, 3),
    )
    self.force = torch.zeros(2, 2, 3)
    self.force[1, :, 2] = 30.0
    scene = SimpleNamespace(
      data=self.robot,
      find_bodies=lambda _: ([0], ["torso_link"]),
    )

    class Scene(dict):
      env_origins = torch.zeros(2, 3)

    self.env = SimpleNamespace(
      scene=Scene(robot=scene, feet_ground_contact=SimpleNamespace(data=SimpleNamespace(force=self.force))),
      num_envs=2,
      device="cpu",
      step_dt=0.02,
    )

  def test_progress_rewards_are_bounded_and_favor_standing(self):
    for reward in (recovery.height_reward, recovery.upright_reward):
      torch.testing.assert_close(reward(self.env), torch.tensor([0.0, 1.0]))
      self.robot.root_link_pos_w[1, 2] = 2.0
      self.assertEqual(reward(self.env)[1].item(), 1.0)
      self.robot.root_link_pos_w[1, 2] = 0.8

  def test_hold_requires_two_loaded_feet_low_speed_and_consecutive_steps(self):
    standing = recovery.StableStanding(None, self.env)
    for _ in range(standing.hold_steps - 1):
      self.assertEqual(standing(self.env).tolist(), [False, False])

    for values, index, invalid in (
      (self.force, (1, 0, 2), 0.0),
      (self.robot.root_link_lin_vel_b, (1, 0), 0.30),
      (self.robot.root_link_ang_vel_b, (1, 0), 0.60),
      (self.robot.body_link_quat_w, (1, 0, 1), 0.70),
    ):
      previous = values[index].item()
      values[index] = invalid
      self.assertEqual(standing(self.env).tolist(), [False, False])
      self.assertEqual(standing.consecutive.tolist(), [0, 0])
      values[index] = previous
      standing.consecutive[1] = standing.hold_steps - 1

    self.assertEqual(standing(self.env).tolist(), [False, True])
    standing.reset(env_ids=torch.tensor([0]))
    self.assertEqual(standing.consecutive.tolist(), [0, standing.hold_steps])
    standing.reset(env_ids=torch.tensor([1]))
    self.assertEqual(standing.consecutive.tolist(), [0, 0])

  def test_success_bonus_and_timeout_are_disjoint(self):
    self.env.episode_length_buf = torch.tensor([400, 400])
    self.env.max_episode_length = 400
    self.env.termination_manager = SimpleNamespace(get_term=lambda _: torch.tensor([False, True]))
    self.assertEqual(recovery.recovery_timeout(self.env).tolist(), [True, False])
    torch.testing.assert_close(
      recovery.success_bonus(self.env) * recovery.SUCCESS_BONUS * self.env.step_dt,
      torch.tensor([0.0, recovery.SUCCESS_BONUS]),
    )

  def test_registration_preserves_unitree_flat_config(self):
    for play in (False, True):
      cfg = load_env_cfg(recovery.TASK_ID, play=play)
      self.assertEqual(cfg.scene.terrain.terrain_type, "plane")
      self.assertEqual(cfg.episode_length_s, recovery.EPISODE_S)
      self.assertEqual(set(cfg.events), {"reset_base", "reset_robot_joints"})
      self.assertEqual(set(cfg.terminations), {"success", "time_out"})
      self.assertFalse(cfg.commands)
    self.assertEqual(load_rl_cfg(recovery.TASK_ID).experiment_name, "g1_recovery_flat")
    walking = load_env_cfg("Unitree-G1-Flat")
    self.assertIn("fell_over", walking.terminations)
    self.assertIn("twist", walking.commands)


class RecoverySimulationTest(unittest.TestCase):
  def test_supine_reset_first_step_and_timeout(self):
    cfg = load_env_cfg(recovery.TASK_ID)
    cfg.scene.num_envs = 2
    cfg.seed = 42
    cfg.episode_length_s = 0.12
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    self.addCleanup(env.close)
    observations, _ = env.reset()
    self.assertEqual({name: tuple(obs.shape) for name, obs in observations.items()},
                     {"actor": (2, 99), "critic": (2, 99)})
    robot = env.scene["robot"].data
    torch.testing.assert_close(recovery.pelvis_height(env), torch.full((2, 1), recovery.RESET_HEIGHT, device=device))
    torch.testing.assert_close(robot.projected_gravity_b,
                               torch.tensor([[-1.0, 0.0, 0.0]] * 2, device=device),
                               atol=1e-5, rtol=0)
    self.assertEqual(env.action_manager.total_action_dim, 29)
    actions = torch.zeros((2, 29), device=device)
    for step in range(1, env.max_episode_length + 1):
      observations, rewards, terminated, timed_out, _ = env.step(actions)
      self.assertTrue(all(obs.isfinite().all() for obs in observations.values()))
      self.assertTrue(rewards.isfinite().all())
      self.assertFalse(terminated.any())
      self.assertEqual(timed_out.tolist(), [step == env.max_episode_length] * 2)
    torch.testing.assert_close(recovery.pelvis_height(env), torch.full((2, 1), recovery.RESET_HEIGHT, device=device))


if __name__ == "__main__":
  unittest.main()
