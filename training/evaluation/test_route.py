"""Checks for the route geometry and navigation state machine."""

import unittest

import numpy as np

from evaluation.route import CourseMap, RouteFollower, build_paths, build_waypoint_paths, load_route


class RouteTests(unittest.TestCase):
  @classmethod
  def setUpClass(cls) -> None:
    cls.course = CourseMap.load()
    cls.route = load_route()
    cls.outbound, cls.returning, cls.smoothed = build_paths(cls.route, cls.course)

  def test_smoothing_preserves_targets_and_clearance(self) -> None:
    self.assertEqual(self.smoothed, ["P6", "P7"])
    self.assertGreaterEqual(float(self.course.clearance_at(self.outbound.xy).min()),
                            self.route["wall_clearance_m"])
    np.testing.assert_allclose(self.returning.xy, self.outbound.xy[::-1])
    for p in self.route["waypoints"]:
      if p["kind"] in {"goal", "start", "end"}:
        self.assertLess(np.linalg.norm(self.outbound.point_at(self.outbound.goal_s[p["id"]])
                                       - [p["x"], p["y"]]), 1e-6)

  def test_goal_order_and_return(self) -> None:
    follower = RouteFollower(self.route, self.outbound, self.returning)
    self.assertEqual(follower.update(np.array([11.0, 4.21]), np.pi).next_goal, "A2")
    self.assertEqual(follower.update(np.array([6.80, 3.45]), np.pi).next_goal, "A2")
    outbound = [p for p in self.route["waypoints"] if p["kind"] in {"goal", "end"}]
    for p in outbound:
      follower.update(np.array([p["x"], p["y"]]), 0.0)
    self.assertEqual(follower.phase, "return")
    returning = [p for p in reversed(self.route["waypoints"]) if p["kind"] in {"goal", "start"}]
    for p in returning:
      follower.update(np.array([p["x"], p["y"]]), 0.0)
    self.assertEqual(follower.phase, "complete")

  def test_turn_in_place_then_drive(self) -> None:
    follower = RouteFollower(self.route, self.outbound, self.returning)
    start = np.array([11.0, 4.21])
    turning = follower.update(start, np.pi / 2)  # the doorway is almost due -x
    self.assertEqual((turning.vx, turning.vy), (0.0, 0.0))
    self.assertLessEqual(abs(turning.yaw_rate), 1.0)
    aligned = follower.update(start, np.pi)
    self.assertGreater(aligned.vx, 0.0)

  def test_turn_keeps_direction_with_target_behind(self) -> None:
    follower = RouteFollower(self.route, self.outbound, self.returning)
    start = np.array([11.0, 4.21])
    target = self.outbound.point_at(0.5) - start
    behind = float(np.arctan2(target[1], target[0])) + np.pi
    first = follower.update(start, behind - 0.05)  # error -(pi - 0.05): turn right
    wrapped = follower.update(start, behind + 0.05)  # error wraps to +(pi - 0.05)
    self.assertLess(first.yaw_rate, 0.0)
    self.assertLess(wrapped.yaw_rate, 0.0)

  def test_speed_feedback_raises_command_when_stalled(self) -> None:
    follower = RouteFollower(self.route, self.outbound, self.returning)
    start = np.array([11.0, 4.21])
    turning = follower.update(start, np.pi / 2, measured_vx=0.0, dt=0.1)
    self.assertEqual(turning.vx, 0.0)
    follower.update(start, np.pi, measured_vx=0.0, dt=0.1)
    for _ in range(10):
      command = follower.update(start, np.pi, measured_vx=0.0, dt=0.1)
    self.assertGreater(command.vx, follower.target_vx)
    self.assertLessEqual(command.vx, 0.8)

  def test_speed_feedback_reduces_command_when_faster_than_target(self) -> None:
    follower = RouteFollower(self.route, self.outbound, self.returning)
    start = np.array([11.0, 4.21])
    follower.update(start, np.pi, measured_vx=1.0, dt=0.1)
    for _ in range(10):
      command = follower.update(start, np.pi, measured_vx=1.0, dt=0.1)
    self.assertLess(command.vx, follower.target_vx)
    self.assertGreaterEqual(command.vx, 0.0)

  def test_simplified_route_walks_or_turns(self) -> None:
    outbound, returning = build_waypoint_paths(self.route, self.course)
    for point in self.route["waypoints"]:
      self.assertLess(np.linalg.norm(outbound.xy - [point["x"], point["y"]], axis=1).min(), 1e-6)
    follower = RouteFollower(self.route, outbound, returning, simplified=True)
    start = np.array([11.0, 4.21])
    first = self.route["waypoints"][1]
    heading = float(np.arctan2(first["y"] - start[1], first["x"] - start[0]))
    walking = follower.update(start, heading)
    self.assertEqual(walking.yaw_rate, 0.0)
    self.assertGreater(walking.vx, 0.0)
    self.assertEqual(walking.vy, 0.0)
    follower.reset()
    turning = follower.update(start, np.pi / 2)
    self.assertEqual((turning.vx, turning.vy), (0.0, 0.0))
    self.assertNotEqual(turning.yaw_rate, 0.0)
    self.assertEqual(follower.active_waypoint()["id"], "P3")


if __name__ == "__main__":
  unittest.main()
