from pathlib import Path

import numpy as np
import pytest

import navigation.follower as follower_module
from navigation.follower import FACING, MAX_TURN, Follower, wrap
from navigation.route import MAX_SPEED, build_path, clearance, load_route, make_route

ROUTES = Path(__file__).resolve().parents[1] / 'routes'
GRID = next(p / 'sim' / 'competition' / 'course_heightmap.npz' for p in Path(__file__).resolve().parents
            if (p / 'sim' / 'competition' / 'course_heightmap.npz').is_file())
COURSE = ROUTES / 'full_course.yaml'
START = (11.0, 4.21)
DT = 0.05


def walk(route, start, yaw, seconds=400.0, lag=0.3, noise=0.0, seed=0, gain=(1.0, 1.0, 1.0), yaw_bias=0.0,
         stall=None, feedback=True):
    """A toy robot: it tracks the command with a lag (s) and some noise. gain scales how much of each it actually
    does; yaw_bias (rad/s) is a turn it adds by itself, as the policy does. stall(xy, command) -> True makes it
    stand still (the policy marching in place at the foot of the stairs). Returns the follower, the trajectory and
    the commands."""
    rng = np.random.default_rng(seed)
    xy, velocity = np.array(start, dtype=float), np.zeros(3)
    follower = Follower(route, xy)
    path, commands = [], []
    for k in range(int(seconds / DT)):
        measured = (velocity[0], velocity[2]) if feedback else (None, None)
        command = follower.update(k * DT, xy, yaw, *measured)
        commands.append(command)
        wanted = command * gain + [0.0, 0.0, yaw_bias]
        if stall is not None and stall(xy, command):
            wanted = np.zeros(3)
        velocity += (wanted - velocity) * DT / lag + rng.normal(0, noise, 3)
        c, s = np.cos(yaw), np.sin(yaw)
        xy = xy + DT * np.array([c * velocity[0] - s * velocity[1], s * velocity[0] + c * velocity[1]])
        yaw = wrap(yaw + DT * velocity[2])
        path.append((xy.copy(), yaw, follower.state, follower.progress))
        if follower.done:
            break
    return follower, path, np.array(commands)


def grid():
    with np.load(GRID) as data:
        return data['heights'], float(data['x0']), float(data['y0']), float(data['res'])


@pytest.mark.parametrize('path', sorted(ROUTES.glob('*.yaml')), ids=lambda p: p.stem)
def test_route_files_load_and_keep_clear_of_walls(path):
    route = load_route(path)
    start = route.waypoints[0].xy if route.waypoints[0].kind == 'start' else (11.6, 4.2)
    assert clearance(build_path(route.with_start(start)), *grid()).min() >= 0.20


def test_the_course_path_passes_exactly_through_every_goal():
    route = load_route(COURSE)
    path = build_path(route)
    for w in route.waypoints:
        if w.kind != 'via':
            assert np.allclose(path.point_at(path.at[w.id]), w.xy)
    assert path.length == pytest.approx(16.656, abs=0.01)   # the same as Kartik's mjlab path


def test_walks_the_whole_course_and_back_passing_every_goal_in_order():
    route = load_route(COURSE)
    follower, path, _ = walk(route, START, np.pi, noise=0.01, gain=(0.7, 1.0, 0.8), yaw_bias=0.06)
    assert follower.done
    order = [p[3] for p in path]
    passed = [n for i, n in enumerate(order) if i == 0 or n != order[i - 1]]
    goals = [w.id for w in route.waypoints if w.kind in ('goal', 'end')]
    back = [w.id for w in reversed(route.waypoints) if w.kind in ('goal', 'start')]
    assert passed == [f'next {g}' for g in goals + back] + ['done']
    assert np.linalg.norm(path[-1][0] - START) <= route.goal_radius + 0.05


def test_turns_on_the_spot_when_facing_away():
    follower = Follower(load_route(COURSE), START)
    vx, vy, wz = follower.update(0.0, START, 2.0 - FACING - 0.1)
    assert (vx, vy) == (0.0, 0.0) and abs(wz) == MAX_TURN
    vx, _, _ = follower.update(0.05, START, 2.0)   # facing P1, the first leg
    assert vx > 0


def test_stalled_robot_is_asked_for_more_up_to_the_cap():
    follower = Follower(load_route(COURSE), START)
    commands = [follower.update(k * DT, START, 2.0, 0.0, 0.0)[0] for k in range(int(6 / DT))]   # facing P1
    assert commands[0] == pytest.approx(follower.target_vx)
    assert commands[int(1 / DT)] < 0.6                 # the P part first
    assert commands[int(4 / DT)] == pytest.approx(MAX_SPEED)   # the I part takes it to the cap within seconds
    assert max(commands) <= MAX_SPEED


def test_the_extra_push_drains_away_once_the_robot_moves():
    follower = Follower(load_route(COURSE), START)
    for k in range(int(10 / DT)):                                      # a long stall: the sum is at the cap
        follower.update(k * DT, START, 2.0, 0.0, 0.0)
    t = 10.0
    for k in range(int(2 / DT)):                                       # it breaks free, at the target speed
        vx = follower.update(t + k * DT, START, 2.0, follower.target_vx, 0.0)[0]
    assert vx < follower.target_vx + 0.05


def test_door_zone_caps_the_push():
    follower = Follower(load_route(COURSE), START)
    commands = [follower.update(k * DT, (10.45, 4.65), np.pi, 0.0, 0.0)[0] for k in range(60)]
    assert max(commands) <= 0.30


def test_robot_faster_than_asked_is_asked_for_less():
    follower = Follower(load_route(COURSE), START)
    for k in range(20):
        vx = follower.update(k * DT, START, 2.0, 1.0, 0.0)[0]   # 2.0 rad: facing P1
    assert vx < follower.target_vx


def test_turn_feedback_makes_up_for_a_robot_that_turns_too_little():
    follower = Follower(load_route(COURSE), START)
    for k in range(20):
        wz = follower.update(k * DT, START, 1.85, 0.3, 0.0)[2]   # 0.15 rad right of P1: room below the cap
    assert abs(wz) > abs(follower.target_wz)


def test_gets_past_a_stall_that_stops_the_robot_without_the_integral():
    """The stairs problem in the sim, on the flat (cruise speed 0.3): the robot marches in place unless asked for
    0.6 m/s or more. Without speed feedback the follower asks for 0.3 for ever, and with only its P part for 0.54."""
    route = load_route(COURSE)

    def stall(xy, command):
        return 4.9 <= xy[0] <= 5.1 and command[0] < 0.6   # between C1 and C2

    follower, path, _ = walk(route, START, np.pi, seconds=200, stall=stall)
    assert min(p[0][0] for p in path) < 2.0   # past it, up the stairs, on the landing
    follower, path, _ = walk(route, START, np.pi, seconds=200, stall=stall, feedback=False)
    assert min(p[0][0] for p in path) > 4.8
    ki, follower_module.SPEED_KI = follower_module.SPEED_KI, 1e-9   # P only, as in Kartik's follower
    try:
        follower, path, _ = walk(route, START, np.pi, seconds=200, stall=stall)
    finally:
        follower_module.SPEED_KI = ki
    assert min(p[0][0] for p in path) > 4.8


def test_a_route_without_a_start_starts_where_the_robot_is():
    route = make_route({'waypoints': [{'x': 11.0, 'y': 3.6, 'kind': 'goal'}, {'x': 11.8, 'y': 3.6}]})
    follower, path, _ = walk(route, (11.6, 4.2), np.pi, seconds=60)
    assert follower.done
    assert np.linalg.norm(path[-1][0] - [11.8, 3.6]) <= route.goal_radius + 0.05


def test_progress_does_not_jump_to_a_later_part_of_the_path_close_by():
    # On the way out the path passes A2 (8.85, 3.45) and later B1 (6.45, 3.45); both legs run along y = 3.45 for a
    # while. A robot near A2 must not be taken for one near B1.
    follower = Follower(load_route(COURSE), START)
    follower.update(0.0, START, np.pi)
    for k, xy in enumerate(np.linspace(START, [9.1, 4.95], 40)):
        follower.update(k * DT, xy, np.pi)
    assert follower.progress_s < follower.path.at['A2']


def test_a_pause_in_updates_does_not_wind_the_push_up():
    # The reviewer's case: the pose is lost for 3 s (no updates) while the robot stands, then comes back.
    follower = Follower(load_route(COURSE), START)
    for k in range(20):
        follower.update(k * DT, START, 2.0, follower.target_vx, 0.0)   # walking as asked
    vx = follower.update(20 * DT + 3.0, START, 2.0, 0.0, 0.0)[0]        # 3 s later, standing
    assert vx < 0.5


def test_after_a_lost_pose_the_loop_starts_over_from_the_target():
    follower = Follower(load_route(COURSE), START)
    for k in range(int(5 / DT)):
        follower.update(k * DT, START, 2.0, 0.0, 0.0)                   # stalled: pushed to the cap
    follower.reset_feedback()                                            # what the navigator does when lost
    vx = follower.update(100.0, START, 2.0, 0.0, 0.0)[0]
    assert vx == pytest.approx(follower.target_vx)


def test_max_speed_caps_a_held_back_robot():
    # In a gantry or against a hand: it doesn't move, however long it is asked to.
    follower = Follower(load_route(COURSE), START, max_speed=0.5)
    commands = [follower.update(k * DT, START, 2.0, 0.0, 0.0)[0] for k in range(int(20 / DT))]
    assert max(commands) <= 0.5


def test_max_speed_caps_the_route_speed_too():
    route = make_route({'speed': 0.7, 'waypoints': [{'x': 11.0, 'y': 3.6}]})
    follower = Follower(route, (11.6, 4.2), max_speed=0.5)
    commands = [follower.update(k * DT, (11.6, 4.2), np.arctan2(-0.6, -0.6))[0] for k in range(5)]
    assert max(commands) <= 0.5


def test_without_speed_feedback_the_command_is_the_target():
    follower = Follower(load_route(COURSE), START, speed_feedback=False)
    for k in range(int(10 / DT)):
        vx, _, wz = follower.update(k * DT, START, 2.0, 0.0, 0.0)
        assert vx == pytest.approx(follower.target_vx) and wz == pytest.approx(follower.target_wz)


def stalled_commands(route, xy, seconds=4.0):
    follower = Follower(route, (4.6, 4.95))
    return [follower.update(k * DT, xy, np.pi, 0.0, 0.0)[0] for k in range(int(seconds / DT))]


def test_stairs_approach_pushes_harder_than_the_stairs():
    """stairs_student.yaml: on the flat before the first riser (x 3.68) a stalled robot gets speed_kp 1.5 and up to 0.65 m/s;
    on the stairs speed_kp 0.4 and at most 0.55 m/s."""
    route = load_route(ROUTES / 'stairs_student.yaml')
    approach, stairs = route.zones
    assert approach.speed_kp == 1.5 and stairs.speed_kp == 0.4
    assert approach.x[0] >= 3.68 + 0.3          # the push ends before the robot reaches the step
    foot, up = stalled_commands(route, (4.3, 4.95)), stalled_commands(route, (3.0, 4.95))
    assert foot[int(1.5 / DT)] > up[int(1.5 / DT)]
    assert max(foot) == pytest.approx(0.65) and max(up) <= 0.55 + 1e-9


def test_max_accel_makes_the_command_rise_smoothly():
    route = load_route(ROUTES / 'stairs_student.yaml')
    commands = stalled_commands(route, (4.3, 4.95))
    rises = np.diff([0.0] + commands)
    assert max(rises) <= 0.5 * DT + 1e-9        # 0.5 m/s^2
    assert commands[int(0.5 / DT)] < 0.3        # from a standstill it builds up over about a second
