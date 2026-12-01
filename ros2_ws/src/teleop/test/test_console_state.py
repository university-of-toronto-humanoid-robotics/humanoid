import pytest

from teleop.console_state import BAD, CAMERA_TIMEOUT, LINK_TIMEOUT, OFF, OK, WARN, ConsoleState, format_time


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def console():
    clock = Clock()
    return ConsoleState(clock=clock, wall_clock=clock), clock


def texts(state):
    return [text for text, _ in state.banners()]


def test_nothing_seen_yet():
    state, _ = console()
    assert state.lights()['ROBOT'][0] == OFF and state.lights()['CAMERA'][0] == OFF
    assert 'ROBOT LINK LOST' in texts(state) and any('CAMERA STALE' in t for t in texts(state))


def test_fresh_then_stale():
    state, clock = console()
    state.on_status(tilt=1.0)
    state.on_frame()
    assert state.lights()['ROBOT'][0] == OK and state.lights()['CAMERA'][0] == OK
    assert texts(state) == []
    clock.t += CAMERA_TIMEOUT + 0.1        # video frozen, status still arriving within the link timeout
    assert state.lights()['CAMERA'][0] == BAD and state.lights()['ROBOT'][0] == OK
    assert any('CAMERA STALE' in t for t in texts(state))
    clock.t += LINK_TIMEOUT
    assert texts(state)[0] == 'ROBOT LINK LOST'   # most serious first


def test_fallen_and_damp():
    state, _ = console()
    state.on_status(tilt=60.0)
    state.on_frame()
    state.on_controller('damp')
    assert texts(state)[:2] == ['FALLEN', 'MOTORS LIMP (damp)']


def test_autonomy_mismatches():
    state, clock = console()
    state.on_status(tilt=0.0)
    state.on_frame()
    state.on_navigator('following')
    assert any('declare SUPERVISED' in t for t in texts(state))     # navigator driving, teleop declared
    state.declare('supervised')
    assert texts(state) == []
    state.declare('full')
    state.on_command((0.3, 0.0, 0.0))
    assert any('OPERATOR INPUT during FULL' in t for t in texts(state))
    clock.t += 2.0                                                  # the operator let go
    state.on_status()
    state.on_frame()
    assert not any('OPERATOR INPUT' in t for t in texts(state))
    with pytest.raises(ValueError):
        state.declare('mostly')


def test_events_logged_once_per_change():
    state, clock = console()
    state.update()                                   # starts the start-up grace period
    state.on_status()
    state.on_frame()
    clock.t += 2.0
    state.on_status()
    state.on_frame()
    state.update()
    _, start = state.take_events()
    clock.t += CAMERA_TIMEOUT + 0.1
    state.on_status()
    state.update()
    state.update()                                   # still stale: no second event
    new, start = state.take_events(start)
    assert [e.text for e in new] == ['CAMERA STALE: the image is not live']
    state.on_frame()
    state.update()
    new, _ = state.take_events(start)
    assert [e.text for e in new] == ['cleared: CAMERA STALE: the image is not live']


def test_trial_timer():
    state, clock = console()
    state.trial_start()
    clock.t += 65
    state.trial_pause()
    clock.t += 100                                   # paused: doesn't count
    state.trial_start()
    clock.t += 5
    assert format_time(state.trial_elapsed()) == '01:10'
    state.trial_reset()
    assert state.trial_elapsed() == 0.0


def test_link_lost_marks_robot_states_as_last_known():
    state, clock = console()
    state.on_status()
    state.on_controller('walk')
    state.on_navigator('following')
    assert state.lights()['WALKING'] == (OK, 'walk')
    clock.t += LINK_TIMEOUT + 0.1
    assert state.lights()['WALKING'] == (WARN, 'last: walk')
    assert state.lights()['NAVIGATOR'] == (WARN, 'last: following')
