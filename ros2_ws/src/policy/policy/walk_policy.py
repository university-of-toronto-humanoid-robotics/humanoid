"""Walking policies for walk_controller, chosen by its policy_type parameter.

A policy takes what the robot measures (the pelvis IMU and the joints), a velocity command (vx, vy, wz) and,
for some, the terrain scan, and returns joint position targets. No ROS and no MuJoCo in here. Add a new type by
writing a class with the same interface and registering it in POLICY_TYPES.
"""
import numpy as np

from height_scan.scan import N_ACROSS, N_ALONG, N_POINTS
from policy import g1


def load_actor(path):
    """An rsl_rl checkpoint's actor: its observation normaliser (mean, std) and MLP layers [(weight, bias)]."""
    import torch  # only to read the checkpoint
    actor = torch.load(path, map_location='cpu', weights_only=True)['actor_state_dict']
    ids = sorted({int(k.split('.')[1]) for k in actor if k.startswith('mlp.')})
    layers = [(actor[f'mlp.{i}.weight'].numpy(), actor[f'mlp.{i}.bias'].numpy()) for i in ids]
    return actor['obs_normalizer._mean'].numpy()[0], actor['obs_normalizer._std'].numpy()[0], layers


def gravity_in_body(quat_wxyz):
    """The direction of gravity (a unit vector) in the frame of a body with this orientation."""
    w, x, y, z = quat_wxyz
    return -np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


class RslRlG1Flat:
    """mjlab's Unitree-G1-Flat actor, from an rsl_rl checkpoint: its observation normaliser, then an ELU MLP.

    Returns the mean action, without sampling.
    """

    dt = 0.02            # s, 50 Hz, as in training
    GAIT_PERIOD = 0.6    # s, the policy's phase clock
    COMMAND_RANGE = ((-0.5, 1.0), (-0.5, 0.5), (-0.5, 0.5))   # vx, vy (m/s), wz (rad/s) it was trained on
    needs_scan = False
    extra_obs = 0        # observations after the 98 proprioceptive ones

    def __init__(self, mean, std, layers):
        self.mean, self.std, self.layers = mean, std, layers
        self.default = g1.default_pose()
        self.scale = 0.25 * g1.effort() / g1.stiffness()  # G1_ACTION_SCALE
        n = len(self.default)
        expected = 3 + 3 + 3 + 2 + 3 * n + self.extra_obs
        if layers[0][0].shape[1] != expected or layers[-1][0].shape[0] != n:
            raise ValueError(f'The checkpoint takes {layers[0][0].shape[1]} observations and gives '
                             f'{layers[-1][0].shape[0]} actions; this policy type expects {expected} and {n}')
        self.reset()

    def reset(self):
        self.last_action = np.zeros(len(self.default))
        self.steps = 0

    @classmethod
    def load(cls, path):
        return cls(*load_actor(path))

    def observation(self, gyro, quat_wxyz, joint_pos, joint_vel, command, scan=None):
        """Unitree-G1-Flat's actor observations, in order."""
        phase = (self.steps * self.dt) % self.GAIT_PERIOD / self.GAIT_PERIOD
        clock = [np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)] if np.linalg.norm(command) >= 0.1 else [0, 0]
        return np.concatenate([
            gyro,  # pelvis angular velocity in the pelvis frame
            gravity_in_body(quat_wxyz), command, clock,
            joint_pos - self.default, joint_vel, self.last_action,
        ])

    def __call__(self, gyro, quat_wxyz, joint_pos, joint_vel, command, scan=None):
        """Joint position targets for the next policy step.

        gyro: pelvis angular velocity (rad/s), and quat_wxyz: pelvis orientation, both from the pelvis IMU.
        joint_pos, joint_vel: the 29 joints in g1.JOINTS order. scan: the 693-point terrain scan, if needs_scan.
        """
        x = self.observation(gyro, quat_wxyz, joint_pos, joint_vel, command, scan)
        x = (x - self.mean) / (self.std + 1e-2)  # rsl_rl's normaliser, eps 1e-2
        for i, (weight, bias) in enumerate(self.layers):
            x = weight @ x + bias
            if i < len(self.layers) - 1:
                x = np.where(x > 0, x, np.expm1(x))
        self.last_action = x
        self.steps += 1
        return self.default + self.scale * x


class RslRlG1HeightMap(RslRlG1Flat):
    """The team's height-map walking tasks, G1-Flat-HeightMap and G1-Rough-HeightMap (training/g1_comp): the flat
    actor's 98 observations followed by the 693-point terrain scan, 791 in all.

    The G1-Comp-<Rough/Course/Crouch-Test> tasks (793: they add a height command and an arm-override flag) are a
    different family, and won't load.
    """

    needs_scan = True
    extra_obs = N_POINTS

    def observation(self, gyro, quat_wxyz, joint_pos, joint_vel, command, scan=None):
        return np.concatenate([super().observation(gyro, quat_wxyz, joint_pos, joint_vel, command), scan])


def student_network():
    """TemporalStudentActor (training/g1_comp/student_actor.py on kartik/rpl) rebuilt in plain PyTorch, with the same
    parameter names so a checkpoint's 'student' state dict loads strictly. [B, 3679] raw observations -> [B, 29]:
    the 214 state values through the saved normaliser ((x - mean) / (std + 0.01), rsl_rl's); each of the 5 scans
    [33, 21] through a small CNN to 128; the 5 of them, plus a learned position each, through a 2-layer transformer;
    then 640 -> 128, joined to the state, through an ELU MLP 342 -> 512 -> 256 -> 256 -> 128 -> 29 (the mean action)."""
    import torch
    from torch import nn

    class Normalizer(nn.Module):
        def __init__(self, n):
            super().__init__()
            self.register_buffer('_mean', torch.zeros(1, n))
            self.register_buffer('_var', torch.ones(1, n))
            self.register_buffer('_std', torch.ones(1, n))
            self.register_buffer('count', torch.tensor(0, dtype=torch.long))

        def forward(self, x):
            return (x - self._mean) / (self._std + 1e-2)

    class Student(nn.Module):
        def __init__(self):
            super().__init__()
            self.obs_normalizer = Normalizer(TemporalStudent.N_STATE)
            self.terrain_encoder = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=4, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(16, 16, kernel_size=4, stride=2, padding=1), nn.ReLU(),
                nn.Flatten(), nn.Linear(640, 128), nn.ReLU())
            self.map_positions = nn.Parameter(torch.zeros(1, TemporalStudent.N_SCANS, 128))
            layer = nn.TransformerEncoderLayer(d_model=128, nhead=4, dim_feedforward=256, dropout=0.0,
                                               batch_first=True, activation='gelu')
            self.map_transformer = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
            self.map_projection = nn.Linear(TemporalStudent.N_SCANS * 128, 128)
            sizes = (TemporalStudent.N_STATE + 128, 512, 256, 256, 128)
            layers = []
            for a, b in zip(sizes, sizes[1:]):
                layers += [nn.Linear(a, b), nn.ELU()]
            self.mlp = nn.Sequential(*layers, nn.Linear(sizes[-1], 29))   # mlp.0, mlp.2, ... mlp.8 as in rsl_rl

        def forward(self, x):
            n = TemporalStudent.N_STATE
            state = self.obs_normalizer(x[:, :n])
            maps = x[:, n:].reshape(-1, TemporalStudent.N_SCANS, 1, N_ALONG, N_ACROSS)
            tokens = self.terrain_encoder(maps.flatten(0, 1)).reshape(-1, TemporalStudent.N_SCANS, 128)
            terrain = self.map_projection(self.map_transformer(tokens + self.map_positions).flatten(1))
            return self.mlp(torch.cat((state, terrain), dim=-1))

    return Student()


class TemporalStudent:
    """The five-map student distilled from the terrain experts (TemporalStudentActor in training/g1_comp/
    student_actor.py on kartik/rpl, e.g. student_v4_2500.pt). 3679 observations, in this order:

      214  the flat actor's 98, but with the last 5 joint_pos (oldest first) in place of the one: gyro (3),
           gravity (3), command (3), gait clock (2), joint_pos - default (5 x 29), joint_vel (29), last action (29)
      693  the scan now, at this step's pelvis pose
      4 x 693  the scans taken at the last 4 map updates before the newest one, newest first

    Each scan is turned from /height_scan's [21 across][33 along] order into the student's [33 along][21 across].
    Training refreshes its map at 3 Hz (every 17 policy steps) and keeps a scan from each refresh; here a scan is
    kept every 17 steps of the policy's own clock. After a reset, every history slot starts as the first frame.

    The checkpoint is the student_*.pt that training saves (its 'student' state dict); the network is rebuilt here
    in plain PyTorch (student_network), so no training code is needed. It runs torch on one thread: with the default
    thread pool a forward pass sometimes took over 100 ms (median about 1 ms for the whole step on one thread).
    """

    dt = 0.02
    GAIT_PERIOD = 0.6
    # Trained on vx 0.2..0.8, vy -0.1..0.1, wz -0.5..0.5; vx 0 is kept so the navigator can stop it.
    COMMAND_RANGE = ((0.0, 0.8), (-0.1, 0.1), (-0.5, 0.5))
    needs_scan = True
    extra_obs = N_POINTS    # the length of one /height_scan message
    JOINT_HISTORY = 5
    N_SCANS = 5
    SNAPSHOT_STEPS = 17     # policy steps between map refreshes in training: 1/3 s rounded up to 0.34 s
    N_STATE = 214
    N_OBS = N_STATE + N_SCANS * N_POINTS   # 3679

    def __init__(self, net):
        """net: the raw 3679 observations (a float32 array) -> 29 actions."""
        self.net = net
        self.default = g1.default_pose()
        self.scale = 0.25 * g1.effort() / g1.stiffness()  # G1_ACTION_SCALE
        out = np.asarray(net(np.zeros(self.N_OBS, dtype=np.float32)))
        if out.shape != (len(self.default),):
            raise ValueError(f'The network gives {out.shape} for {self.N_OBS} observations; expected '
                             f'({len(self.default)},)')
        self.reset()

    @classmethod
    def load(cls, path):
        import torch
        torch.set_num_threads(1)
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if saved.get('observation_dim', cls.N_OBS) != cls.N_OBS or saved.get('student_kind') is not None:
            raise ValueError(f'{path} is not a five-map TemporalStudentActor checkpoint (observation_dim '
                             f'{saved.get("observation_dim")}, student_kind {saved.get("student_kind")})')
        module = student_network()
        module.load_state_dict(saved['student'], strict=True)
        module.eval()

        def net(x):
            with torch.inference_mode():
                return module(torch.from_numpy(x)[None])[0].numpy()
        return cls(net)

    def reset(self):
        self.last_action = np.zeros(len(self.default))
        self.steps = 0
        self.joint_history = None      # oldest first
        self.snapshots = None          # newest first
        self.last_snapshot = 0

    def observation(self, gyro, quat_wxyz, joint_pos, joint_vel, command, scan=None):
        joint = joint_pos - self.default
        if self.joint_history is None:
            self.joint_history = [joint] * self.JOINT_HISTORY
        else:
            self.joint_history = self.joint_history[1:] + [joint]
        phase = (self.steps * self.dt) % self.GAIT_PERIOD / self.GAIT_PERIOD
        clock = [np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)] if np.linalg.norm(command) >= 0.1 else [0, 0]

        now = np.asarray(scan, dtype=float).reshape(N_ACROSS, N_ALONG).T.ravel()
        if self.snapshots is None:
            self.snapshots, self.last_snapshot = [now] * self.N_SCANS, self.steps
        elif self.steps - self.last_snapshot >= self.SNAPSHOT_STEPS:
            self.snapshots, self.last_snapshot = [now] + self.snapshots[:-1], self.steps
        return np.concatenate([
            gyro, gravity_in_body(quat_wxyz), command, clock,
            *self.joint_history, joint_vel, self.last_action,
            now, *self.snapshots[1:],
        ])

    def __call__(self, gyro, quat_wxyz, joint_pos, joint_vel, command, scan=None):
        x = self.observation(gyro, quat_wxyz, joint_pos, joint_vel, command, scan).astype(np.float32)
        action = np.asarray(self.net(x), dtype=float)
        self.last_action = action
        self.steps += 1
        return self.default + self.scale * action


POLICY_TYPES = {'rsl_rl_g1_flat': RslRlG1Flat, 'rsl_rl_g1_heightmap': RslRlG1HeightMap,
                'student_v4': TemporalStudent}


def make_policy(kind, path):
    if kind not in POLICY_TYPES:
        raise ValueError(f'Unknown policy type "{kind}"; known: {", ".join(POLICY_TYPES)}')
    return POLICY_TYPES[kind].load(path)


def handover(old, new):
    """Let `new` take over from `old` while the robot walks, from one policy step to the next.

    `new` forgets its own memory (as at the start of a training episode: a student's joint and scan history fill
    with the first frame it sees) but keeps two things from `old`, so the walk carries on:
      - the gait clock (steps): every policy here steps on the same 0.6 s cycle, so the legs stay in rhythm;
      - the last action: what the motors are actually doing, closer to the truth than zeros.
    """
    if new.dt != old.dt or new.GAIT_PERIOD != old.GAIT_PERIOD:
        raise ValueError('Policies with different control periods or gait cycles cannot hand over mid-walk')
    new.reset()
    new.last_action = np.array(old.last_action, dtype=float, copy=True)
    new.steps = old.steps
