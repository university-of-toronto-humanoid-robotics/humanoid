from types import SimpleNamespace

import numpy as np
import pytest

from height_scan.scan import N_ACROSS, N_ALONG, N_POINTS
from policy import g1, lowcmd
from policy.walk_policy import RslRlG1Flat, RslRlG1HeightMap, TemporalStudent, gravity_in_body, handover

N = 29
UPRIGHT = (1.0, 0.0, 0.0, 0.0)


def actor(observations, rng):
    """A random network of the right shape, as load_actor would return it."""
    layers = [(rng.normal(size=(16, observations)), rng.normal(size=16)), (rng.normal(size=(N, 16)), rng.normal(size=N))]
    return rng.normal(size=observations), rng.uniform(0.5, 2.0, observations), layers


def fake_lowcmd(rng):
    motors = [SimpleNamespace(mode=1, q=float(q), dq=0.0, tau=0.0, kp=40.0, kd=2.5, reserve=0)
              for q in rng.normal(size=lowcmd.N_MOTORS)]
    return SimpleNamespace(mode_pr=0, mode_machine=5, motor_cmd=motors, reserve=[0, 0, 0, 0])


def unitree_crc(words):
    """Unitree's crc32_core, as written in unitree_ros2's motor_crc_hg.cpp."""
    crc = 0xFFFFFFFF
    for word in words:
        bit = 1 << 31
        for _ in range(32):
            if crc & 0x80000000:
                crc = ((crc << 1) & 0xFFFFFFFF) ^ 0x04C11DB7
            else:
                crc = (crc << 1) & 0xFFFFFFFF
            if word & bit:
                crc ^= 0x04C11DB7
            bit >>= 1
    return crc


def test_joints_and_gains_match_unitrees_deploy_config():
    # training/unitree_rl_mjlab/deploy/robots/g1/config/policy/velocity/v0/params/deploy.yaml
    assert len(g1.JOINTS) == N
    assert g1.JOINTS[3] == 'left_knee_joint' and g1.JOINTS[12] == 'waist_yaw_joint'
    assert g1.JOINTS[22] == 'right_shoulder_pitch_joint'
    assert g1.default_pose() == pytest.approx(
        [-0.1, 0, 0, 0.3, -0.2, 0, -0.1, 0, 0, 0.3, -0.2, 0, 0, 0, 0,
         0.35, 0.18, 0, 0.87, 0, 0, 0, 0.35, -0.18, 0, 0.87, 0, 0, 0])
    assert g1.stiffness()[[0, 1, 4, 15, 20]] == pytest.approx([40.2, 99.1, 28.5, 14.3, 16.8], abs=0.05)
    assert g1.damping()[[0, 1, 4, 15, 20]] == pytest.approx([2.6, 6.3, 1.8, 0.9, 1.1], abs=0.05)


def test_crc_matches_unitrees_and_notices_a_change():
    msg = fake_lowcmd(np.random.default_rng(0))
    fields = [msg.mode_pr, msg.mode_machine]
    for m in msg.motor_cmd:
        fields += [m.mode, m.q, m.dq, m.tau, m.kp, m.kd, m.reserve]
    words = np.frombuffer(lowcmd._LAYOUT.pack(*fields, *msg.reserve), dtype='<u4')
    assert len(words) == 1 + 7 * 35 + 4     # the C struct, without its crc
    assert lowcmd.crc(msg) == unitree_crc(int(w) for w in words)
    before = lowcmd.crc(msg)
    msg.motor_cmd[7].q += 0.01
    assert lowcmd.crc(msg) != before


def test_gravity_in_body():
    assert gravity_in_body(UPRIGHT) == pytest.approx([0, 0, -1])
    half = np.sqrt(0.5)
    assert gravity_in_body((half, 0, half, 0)) == pytest.approx([1, 0, 0])    # pitched 90 deg nose down
    assert gravity_in_body((half, half, 0, 0)) == pytest.approx([0, -1, 0])   # rolled 90 deg onto its right side


def test_flat_observation_order_and_gait_clock():
    rng = np.random.default_rng(1)
    policy = RslRlG1Flat(*actor(98, rng))
    gyro, pos, vel = rng.normal(size=3), rng.normal(size=N), rng.normal(size=N)
    obs = policy.observation(gyro, UPRIGHT, pos, vel, np.array([0.5, 0.0, 0.1]))
    assert len(obs) == 98
    assert obs[:3] == pytest.approx(gyro)
    assert obs[3:6] == pytest.approx([0, 0, -1])
    assert obs[6:9] == pytest.approx([0.5, 0.0, 0.1])
    assert obs[9:11] == pytest.approx([0, 1])                   # start of the gait cycle
    assert obs[11:40] == pytest.approx(pos - g1.default_pose())
    assert obs[40:69] == pytest.approx(vel)
    assert obs[69:] == pytest.approx(np.zeros(N))               # no action yet
    standing = policy.observation(gyro, UPRIGHT, pos, vel, np.zeros(3))
    assert standing[9:11] == pytest.approx([0, 0])              # the clock stops with no command


def test_action_becomes_targets_and_is_remembered():
    rng = np.random.default_rng(2)
    policy = RslRlG1Flat(*actor(98, rng))
    args = (np.zeros(3), UPRIGHT, g1.default_pose(), np.zeros(N), np.array([0.5, 0, 0]))
    target = policy(*args)
    scale = 0.25 * g1.effort() / g1.stiffness()
    assert target == pytest.approx(g1.default_pose() + scale * policy.last_action)
    assert policy.observation(*args)[69:] == pytest.approx(policy.last_action)
    assert policy.steps == 1
    policy.reset()
    assert policy.steps == 0 and not policy.last_action.any()


def test_heightmap_policy_appends_the_scan():
    rng = np.random.default_rng(3)
    policy = RslRlG1HeightMap(*actor(98 + N_POINTS, rng))
    scan = rng.uniform(0.5, 1.0, N_POINTS)
    obs = policy.observation(np.zeros(3), UPRIGHT, np.zeros(N), np.zeros(N), np.zeros(3), scan)
    assert len(obs) == 791 and obs[98:] == pytest.approx(scan)


def test_wrong_size_checkpoint_is_refused():
    with pytest.raises(ValueError, match='793'):
        RslRlG1HeightMap(*actor(793, np.random.default_rng(4)))


class FakeNet:
    """Stands in for the student's TorchScript network: remembers its inputs, returns fixed actions."""

    def __init__(self, rng):
        self.action, self.inputs = rng.normal(size=N), []

    def __call__(self, x):
        self.inputs.append(np.array(x))
        return self.action


def student_scans(obs):
    return obs[TemporalStudent.N_STATE:].reshape(TemporalStudent.N_SCANS, N_ALONG, N_ACROSS)


def training_scan_history(scans, map_hz=3.0, dt=0.02):
    """A port of StudentHeightMap's history (training/g1_comp/student_mapping/observation.py, kartik/rpl), one env:
    on a map update the newest scan is pushed; the observation is the scan now and history slots 1..4."""
    history, last_map_time, fresh, out = np.zeros((5, N_POINTS)), -1e6, True, []
    for step, scan in enumerate(scans):
        now = step * dt
        current = scan.reshape(N_ACROSS, N_ALONG).T.reshape(-1)    # ROS [21][33] -> student [33][21]
        if now - last_map_time >= 1 / map_hz or fresh:
            history[1:] = history[:-1].copy()
            history[0] = current
            if fresh:
                history[:] = current
            last_map_time, fresh = now, False
        out.append(np.concatenate([current[None], history[1:5]]))
    return out


def test_student_state_is_the_flat_layout_with_five_joint_positions():
    rng = np.random.default_rng(5)
    policy = TemporalStudent(FakeNet(rng))
    gyro, vel, command = rng.normal(size=3), rng.normal(size=N), np.array([0.5, 0.0, 0.1])
    scan = rng.uniform(0.5, 1.0, N_POINTS)
    positions = [rng.normal(size=N) for _ in range(7)]
    for i, pos in enumerate(positions):
        obs = policy.observation(gyro, UPRIGHT, pos, vel, command, scan)
        policy.steps += 1
        assert len(obs) == 3679
        assert obs[:3] == pytest.approx(gyro) and obs[3:6] == pytest.approx([0, 0, -1])
        assert obs[6:9] == pytest.approx(command)
        history = obs[11:11 + 5 * N].reshape(5, N)
        expected = [positions[max(i - 4 + k, 0)] for k in range(5)]    # oldest first, the first frame repeated
        assert history == pytest.approx(np.array(expected) - g1.default_pose())
        assert obs[156:185] == pytest.approx(vel)
        assert obs[185:214] == pytest.approx(np.zeros(N))


def test_student_scan_is_transposed_to_along_by_across():
    policy = TemporalStudent(FakeNet(np.random.default_rng(6)))
    scan = np.arange(N_POINTS, dtype=float)        # /height_scan: index = across * 33 + along
    obs = policy.observation(np.zeros(3), UPRIGHT, np.zeros(N), np.zeros(N), np.zeros(3), scan)
    now = student_scans(obs)[0]
    assert now.shape == (33, 21)
    for along, across in [(0, 0), (32, 0), (0, 20), (12, 7)]:
        assert now[along, across] == across * N_ALONG + along


def test_student_scan_history_matches_training():
    rng = np.random.default_rng(7)
    scans = [rng.uniform(0.5, 1.0, N_POINTS) for _ in range(120)]
    net = FakeNet(rng)
    policy = TemporalStudent(net)
    for scan in scans:
        policy(np.zeros(3), UPRIGHT, g1.default_pose(), np.zeros(N), np.array([0.5, 0, 0]), scan)
    for step, (got, want) in enumerate(zip(net.inputs[1:], training_scan_history(scans))):
        assert student_scans(got).reshape(5, -1) == pytest.approx(want, abs=1e-6), f'step {step}'


def test_student_action_targets_and_reset():
    rng = np.random.default_rng(8)
    net = FakeNet(rng)
    policy = TemporalStudent(net)
    args = (np.zeros(3), UPRIGHT, g1.default_pose(), np.zeros(N), np.array([0.5, 0, 0]), np.ones(N_POINTS))
    target = policy(*args)
    assert target == pytest.approx(g1.default_pose() + 0.25 * g1.effort() / g1.stiffness() * net.action)
    assert net.inputs[-1].dtype == np.float32
    policy(*args)
    assert net.inputs[-1][185:214] == pytest.approx(net.action, abs=1e-6)
    policy.reset()
    assert policy.steps == 0 and policy.joint_history is None and policy.snapshots is None


def test_student_network_of_the_wrong_size_is_refused():
    with pytest.raises(ValueError, match='3679'):
        TemporalStudent(lambda x: np.zeros(12))



def test_handover_keeps_the_gait_clock_and_the_last_action():
    rng = np.random.default_rng(9)
    walk = RslRlG1Flat(*actor(98, rng))
    pose = g1.default_pose() + rng.normal(scale=0.05, size=N)
    args = (np.zeros(3), UPRIGHT, pose, np.zeros(N), np.array([0.4, 0.0, 0.0]))
    # 37 steps into a walk. Set, not stepped: a random network fed its own actions grows without bound.
    walk.steps, walk.last_action = 37, rng.normal(size=N)
    net = FakeNet(rng)
    stairs = TemporalStudent(net)
    stairs(*args, np.ones(N_POINTS))          # an earlier run, which the handover must forget
    handover(walk, stairs)
    assert stairs.steps == walk.steps == 37
    assert stairs.last_action == pytest.approx(walk.last_action) and stairs.last_action is not walk.last_action
    stairs(*args, np.zeros(N_POINTS))
    obs = net.inputs[-1]
    assert obs[9:11] == pytest.approx(walk.observation(*args)[9:11], abs=1e-6)   # same point in the gait cycle
    assert obs[185:214] == pytest.approx(walk.last_action, abs=1e-6)            # the walker's last action
    history = obs[11:156].reshape(5, N)
    assert history == pytest.approx(np.tile(pose - g1.default_pose(), (5, 1)), abs=1e-6)  # filled with now
    assert np.all(student_scans(obs) == 0.0)                                   # no scan from the earlier run


def test_handover_needs_the_same_control_period():
    rng = np.random.default_rng(10)
    old, new = RslRlG1Flat(*actor(98, rng)), RslRlG1Flat(*actor(98, rng))
    new.dt = 0.01
    with pytest.raises(ValueError, match='control periods'):
        handover(old, new)
