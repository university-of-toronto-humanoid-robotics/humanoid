# G1 fall recovery (HoST)

Reinforcement learning policies that stand the Unitree G1 up after a fall, from its back,
front or side, on flat ground, ramps and stairs.

| | |
|---|---|
| **Paper replicated** | *Learning Humanoid Standing-up Control across Diverse Postures* (HoST), Huang et al., RSS 2025: [paper](https://arxiv.org/abs/2502.08378), [code](https://github.com/OpenRobotLab/HoST) |
| **Simulator** | HoST: Isaac Gym. Here: mjlab 1.2.0 with MuJoCo Warp 3.5.0 |
| **Robot** | HoST: 23-joint G1. Here: 29-joint G1, with the same 23 joints controlled |
| **Sensors** | joint encoders and pelvis IMU, no cameras |
| **Policies to train** | one supine (on its back), one prone (face down); both include side-lying starts |
| **Status (Dec 1, 2026)** | Implemented. **No trained policy yet**, so the paper's results are not reproduced. Not tested on the robot. |

**Contents:** [Capabilities](#target-capabilities) · [Tasks](#tasks) ·
[Comparison with HoST](#comparison-with-host) · [Method](#method) · [Rewards](#rewards) ·
[Domain randomization](#domain-randomization) · [Training](#training) ·
[Testing](#testing) · [Robot interface](#robot-interface) · [Files](#files)

## Target capabilities

Training goals, not results:

| Surface | Supine policy (`HoST-Supine-Mixed`) | Prone policy (`HoST-Prone-Mixed`) |
|---|---|---|
| Flat ground | back or side, any direction | face down or side, any direction |
| Ramp, 1-17° (course: 15°) | back or side, head uphill or downhill | face down or side, head uphill or downhill |
| Stairs, 10-21.5 cm steps (course: 20.3 cm) | back or side, 4 directions | face down or side, 4 directions |
| Platform, 22-46 cm high | back, legs over the edge | not trained |
| Wall, 14-84° incline | sitting against it | not trained |

- **Policy choice:** based on gravity's x component in the pelvis frame after the fall:
  negative means supine, otherwise prone. The 19-situation test does this automatically;
  on the robot, the operator can choose.
- **Out of scope:** walking, choosing a safe place to stand, the stairs' side panels, and
  robot software integration.

## Tasks

All tasks have the same inputs and outputs. The main ones are in bold.

| Task | Starting position | Iterations | Source |
|---|---|---|---|
| **`HoST-Ground`** | on its back, flat ground; baseline for comparing with the paper | 12,000 | HoST |
| **`HoST-Prone-Mixed`** | all prone-policy starts listed above | 20,000 | added |
| **`HoST-Supine-Mixed`** | all supine-policy starts listed above | 20,000 | added |
| `HoST-Prone` | face down, flat ground | 12,000 | HoST |
| `HoST-Platform` | on its back on a 22-46 cm platform, legs over the edge | 12,000 | HoST |
| `HoST-Wall` | sitting against a 14-84° incline, 1 m tall | 7,500 | HoST |
| `HoST-Slope` | on its back on a 1-15° slope, head uphill | 10,000 | HoST |
| `HoST-Stairs` | on its back or side on the stairs, 4 directions | 12,000 | added |
| `HoST-All` | supine, prone, side and random falls in one policy (experiment) | 25,000 | added |

The stairs have 5 steps with 24 cm treads and a 1.22 m landing, and are 3 m wide.

## Comparison with HoST

The paper and HoST's released code disagree in places. This port uses the code's values,
except for how long joint targets are held (see [Different](#different)).

### Same

| Part | Kept from HoST |
|---|---|
| Observations | contents, scaling, noise and 6-frame history |
| Control | action formula, 50 Hz policy, 200 Hz simulation, and Kp/Kd gains for the 23 joints |
| Learning | network sizes, PPO settings, four critics, group weights and L2C2 loss |
| Rewards | all formulas and weights in HoST's 5 tasks, including the changes for each task |
| Training help | upward pull and action limit: values, steps and conditions |
| Randomization | all ranges except restitution (bounciness) |
| HoST's 5 tasks | starting poses, terrain ranges, settling times and iterations |
| Testing | success rule, 5 rounds of 250 robots, randomization on, no sensor noise or pull, β = 0.25 |

`scripts/check_ppo.py` compares the main learning calculations with a copy of HoST's.

### Different

| Part | HoST | Here | Reason |
|---|---|---|---|
| Joints | 23 | 29; the extra 6 (waist roll/pitch, wrist pitch/yaw) are held at 0 | different G1 version |
| Motors | PD torques computed in code | MuJoCo position actuators with the same gains | HoST's method would be unstable on the light arm joints in MuJoCo |
| Joint targets | code: updated every 5 ms | held for 20 ms, as in the paper | matches the robot; `TARGET_UPDATE` in `params.py` switches this |
| Body contact | HoST's G1 model | friction on every collision shape, plus torso and pelvis boxes | in Unitree's MuJoCo model, only the feet have friction and the torso would roll |
| Restitution | randomized | not included | no equivalent setting in MuJoCo |
| Policies | one per terrain | one supine and one prone, each on several surfaces (the single-terrain tasks are also available) | fewer policies to switch between on the robot |
| Test length | 5 s | 10 s by default, including the fall (`--seconds` changes it) | more time to get up and stay up |

Supine and prone stay separate because the paper reports worse results when they are
trained together.

### Added

- Course stairs, ramps up to 17°, side-lying training starts and random falls (`HoST-All`
  only).
- Mixed-surface tasks, with rewards that depend on the surface.
- On stairs and in mixed tasks, height is measured from the ground under the pelvis, so
  lying across stairs doesn't count as standing.
- A 19-situation test that chooses the policy from the direction of gravity.

<details>
<summary><b>Paper and code disagreements</b></summary>

| Setting | Paper | HoST code (used here) |
|---|---|---|
| Joint speed penalty | -1e-4 | -1e-3 |
| Joint target distance penalty | -0.25 | -2.5e-4 |
| L2C2 weights (actor, critics) | 1, 0.1 | 0.111, 0.0111 (`HoST-Wall` critics: 0.0278) |
| Vertical center-of-mass shift | ±8 cm | ±6 cm |
| Control delay | 0-100 ms | 0-20 ms |
| Platform height | 20-92 cm | 22-46 cm |
| Pelvis height reward | squared error | absolute error |
| Parallel soles: height variance below 0.05 | heights in meters | heights × 10 |
| Starting joint scale (platform, wall, slope) | ×0.9-1.1 | ×0.8-1.2 |

</details>

## Method

### Policy

| Part | Details |
|---|---|
| **Input (456)** | 6 frames of 76 values, oldest first: angular velocity ×0.25 (3), gravity direction (3), joint positions (23), joint speeds ×0.05 (23), last action (23), β (1) |
| **Output (23)** | `joint target = current position + β × action`, at 50 Hz |
| **Networks** | actor 512-256-128 with tanh output; four critics, each 512-256; ELU activations |

| Joints | Hip | Knee | Ankle | Waist yaw, shoulder, elbow, wrist roll | Held waist | Held wrist |
|---|---|---|---|---|---|---|
| **Kp / Kd** | 150 / 4 | 200 / 6 | 40 / 2 | 100 / 4 | 200 / 5 | 20 / 0.5 |

### Learning

- **PPO:** 50 steps per robot per iteration, 5 epochs, 4 minibatches, learning rate 1e-3
  (adaptive, target KL 0.01), clip 0.2, entropy 0.01, γ 0.99, λ 0.95.
- **Four critics:** one per reward group. Their normalized advantages are combined using
  the group weights.
- **L2C2:** an extra loss that makes the actor and critics respond smoothly to small input
  changes.

### Episodes

1. The robot is dropped in its starting pose and settles without policy control: 0.6 s,
   or 1 s on walls and stairs, and for flat-ground starts in `HoST-All`. Wall starts also
   get a 100 N push toward the wall.
2. The policy takes over until the 10 s episode ends.

Every task ends an episode early if the simulation becomes unstable (joint speed over
300 rad/s or pelvis speed over 20 m/s). Three tasks have extra limits:

| Task | Ends early if |
|---|---|
| `HoST-Platform` | the pelvis is below 0.2 m, or the feet are above 0.35 m |
| `HoST-Wall` | the head is below 0.2 m, or the feet are above 0.35 m |
| `HoST-Slope` | the pelvis is more than 0.1 m below the feet |

### Training help (curriculum)

When a group of robots finishes its episodes with an average head height above 0.9 m,
both values drop by one step for those robots:

| Help | Start → end | Step | Details |
|---|---|---|---|
| Upward pull on the torso | 200 → 0 N | 20 N | Supine tasks: only while the pelvis is nearly upright. Prone tasks and `HoST-All`: at any angle. |
| Action limit β | 1 → 0.25 | 0.02 | Smaller values limit how far each action moves the joint target. |

Terrain difficulty doesn't increase during training: robots are spread across all levels
from the start.

## Rewards

In these tables:
- **Prone** means `HoST-Prone` and `HoST-Prone-Mixed`.
- **Non-flat** means platform, wall, slope, ramp or stairs. In mixed tasks, these changes
  depend on each robot's surface.
- The robot is **rising** when its pelvis is above 0.45 m, and **standing** when it is
  above 0.65 m (`HoST-Slope`: 0.40 m and 0.60 m).

All groups except Task are multiplied by the 0.02 s time step.

### Task: get up (group weight 2.5; prone: 1)

The two rewards are multiplied together, and each is at most 1.

| Reward | Highest when |
|---|---|
| Head height | at least 1 m above the feet (stairs and mixed tasks: above the ground under the pelvis) |
| Orientation | the pelvis is upright |

### Regularization: smooth, safe motion (group weight 0.1)

| Penalty | Weight | Penalty | Weight |
|---|---|---|---|
| Joint acceleration² | -2.5e-7 | Joint speed² | -1e-3 |
| Change in action² | -0.01 | Distance from joint target² | -2.5e-4 |
| Action jerkiness² (second difference) | -0.01 | Past 90% of a joint's position limits | -100 |
| Torque² | -2.5e-6 | Past 90% of a joint's speed limit | -1 |
| Joint power | -2.5e-5 | | |

### Style: how it gets up (group weight 1)

| Reward or penalty | Weight | Changes |
|---|---|---|
| Soles parallel to the ground | +20 | prone: off |
| Shins vertical while rising or standing | +10 | prone: thighs instead, at any height |
| Each foot low and horizontally near the pelvis while standing | +2.5 | |
| Low roll and pitch speed while rising or standing | +1 | prone: +25 |
| Legs mirror each other | off | platform and wall: +1 |
| Waist yaw past 1.4 rad | -10 | |
| Hip yaw: one side past 1.4 rad, or both past 0.9 rad | -10 | |
| Hip roll: one side past 1.4 rad, or both past 0.9 rad | -10 | |
| Hip pitch: one side past 0.9 rad, or both past 0.8 rad | off | prone: -10 |
| Feet more than 0.9 m apart | -10 | |
| Arms too far inward (shoulder roll) | -2.5 | `HoST-Wall` and `HoST-Slope`: different angle limits |
| Knee past 2.85 rad, or bent backward past 0.06 rad | -0.25 | non-flat: -10 |
| Foot hits something sideways (horizontal force over 3× vertical) | off | non-flat: -25 |

### Post-task: stay standing (group weight 1)

All apply only while standing, except the last one.

| Reward | Weight |
|---|---|
| Low roll and pitch speed | +10 |
| Low horizontal speed | +10 |
| Pelvis upright | +10 |
| Pelvis at 0.75 m (`HoST-Slope`: 0.70 m) | +10 |
| Arms and waist near their standing pose | +10 |
| Feet at the same height | +2.5 |
| Legs mirror each other, at any height (prone only) | +10 |

Formulas: [`mdp.py`](mdp.py). Weights: [`params.py`](params.py).

## Domain randomization

| What | Range | Chosen |
|---|---|---|
| Mass of each body part except the torso | ×0.8-1.2 | once per robot |
| Extra torso mass | -2 to +5 kg | once per robot |
| Torso center of mass | ±12 cm in x and y, ±6 cm in z | once per robot |
| Friction of the robot's collision shapes | 0.1-1.0 | once per robot |
| Kp and Kd | ×0.85-1.15 (prone: ×0.85-1.25) | per joint, every episode |
| Motor strength | ×0.9-1.1 | per joint, every episode |
| Constant torque error | ±5% of the torque limit | per joint, every episode |
| Control delay | 0-20 ms | every episode |
| Starting joint angles | start pose ×0.9-1.1, then ±0.1 rad¹ | every episode |
| Side-lying starts | rolled 50-90° from supine or prone | every episode |

Kp, Kd, motor strength, torque error and delay apply to the 23 controlled joints.

**Sensor noise (every step):** angular velocity ±0.2 rad/s, gravity direction ±0.05,
joint position ±0.01 rad, joint speed ±1.5 rad/s, β ±0.025.

**Pushes:** there are no random pushes in training. Constant pushes are part of the
robustness test.

¹ ×0.8-1.2 for platform and wall starts, `HoST-Slope`, and `HoST-Supine-Mixed` ramps.
Random falls use random joint angles.

## Training

Train each main policy from scratch: `HoST-Ground`, `HoST-Prone-Mixed`, then
`HoST-Supine-Mixed`.

| Where | Instructions | Tested so far |
|---|---|---|
| Docker + NVIDIA GPU | below | short training runs, stopping and continuing |
| Google Colab | [open the notebook](https://colab.research.google.com/github/university-of-toronto-humanoid-robotics/humanoid/blob/marki-standup/training/g1_host/colab/train_host.ipynb); run cells 1-5, then cell 6 (**START**) or 7 (**CONTINUE**) | most cells, in Docker; not confirmed on Colab |
| Killarney (H100) | [`cluster/README.md`](cluster/README.md) | no successful run yet |

### Docker

Requires an NVIDIA driver version 580 or newer. With the
[team container](../../README.md) running, open a shell from the repo root:

```bash
docker compose -f docker/compose.<os>.yaml exec dev bash
```

Inside the container:

```bash
source /opt/mjlab/bin/activate && cd /workspaces/humanoid/training && mkdir -p logs
pgrep -af "[t]rain.py"      # prints nothing if no training is running
```

**START** from zero. Use a new run name each time: reusing one starts over and overwrites
the log.

```bash
setsid nohup python g1_host/scripts/train.py HoST-Ground --agent.run-name ground1 --env.scene.num-envs 2048 > logs/ground1.log 2>&1 &
```

**CONTINUE** from the newest saved model. If that run has no saved model, this starts from
zero.

```bash
setsid nohup python g1_host/scripts/train.py HoST-Ground --continue ground1 --env.scene.num-envs 2048 >> logs/ground1.log 2>&1 &
```

**WATCH** or **STOP**:

```bash
tail -f logs/ground1.log    # Ctrl+C stops watching, not training
pkill -f "[t]rain.py"       # stops training
```

- Models are saved in `logs/rsl_rl/<task>/<date>_<run name>/` at the first iteration, then
  every 100. Stopping loses any progress since the last save.
- For another policy, change the task, run name and log name.
- `--agent.max-iterations` changes the length. With `--continue`, it is the total.

Speed of `HoST-Ground` on an RTX 4060 Laptop GPU (8 GB):

| Robots | Seconds per iteration | 12,000 iterations |
|---|---|---|
| 1,024 | 4.0 | 13 h |
| 2,048 (recommended for this GPU) | 6.3 | 21 h |
| 4,096 (HoST's setting) | 67 in training; 10.7 in a short test (cause unknown) | about 9 days |

The mixed tasks and other GPUs have not been timed.

### Progress

Run `tensorboard --logdir logs/rsl_rl --bind_all`, or check the log. These values are under
`Curriculum/force_and_bound/`:

| Value | Expected change |
|---|---|
| `pull_force` | 200 → 0 |
| `beta` | 1 → 0.25 |
| `success_rate` | toward 1; includes help from the pull until `pull_force` reaches 0 |

## Testing

Stop training, then run these in the container from `training/`:

```bash
# One policy, with a video
python g1_host/scripts/eval.py --task HoST-Ground --run ground1 --video

# Same, plus robustness: +4 to 12 kg, center of mass ±5 and ±10 cm, constant 25-100 N pushes
python g1_host/scripts/eval.py --task HoST-Ground --run ground1 --robustness

# Both policies in all 19 situations, with videos
python g1_host/scripts/eval.py --gallery --supine <model.pt> --prone <model.pt> --video

# Check the code without a trained model
python g1_host/scripts/check_ppo.py
python g1_host/scripts/check.py all
```

- **Success:** the pelvis rises above 0.7 m (`HoST-Slope`: 0.6 m above the feet) and never
  drops below 0.5 m afterward.
- **Other measurements:** time to stand, foot movement after standing, smoothness, and
  energy used before standing.
- **Output:** results go to `logs/eval/`, and videos to `logs/videos/host/`.

| Surface | Situations |
|---|---|
| Flat (5) | back, face down, left side, right side, random fall* |
| Platform (1) | on the back, 30 cm high |
| Wall (2) | sitting, 30° and 60° |
| Slope and ramp (6) | 10°: on the back, head up or down. 15°: on the back, head up, down or sideways*; face down, head down |
| Stairs, 20.3 cm steps (5) | on the back, head up, down or sideways; face down, head down; random fall* |

\* Not a training start for either main mixed policy.

## Robot interface

Not integrated with the robot yet. Each run folder with saved models also has:

| File | Contents |
|---|---|
| `policy.onnx` | the folder's newest saved policy: 456 inputs, 23 outputs from -1 to 1 |
| `policy_meta.json` | joint order, Kp/Kd, β and input layout |

At 50 Hz, send `joint target = measured position + 0.25 × action` and hold the other 6
joints at 0. On the real G1, the paper used β = 0.3 and raised Kp to 200 for the hips and
275 for the knees.

## Files

| File | Contents |
|---|---|
| [`params.py`](params.py) | HoST's values and the added settings, with sources |
| [`tasks.py`](tasks.py) | the 9 tasks: starts, rewards and randomization |
| [`mdp.py`](mdp.py) | observations, reward formulas and early episode endings |
| [`events.py`](events.py) | starting poses, motor randomization and curriculum |
| [`actions.py`](actions.py) | joint targets, upward pull and settling |
| [`terrains.py`](terrains.py) | platforms, walls, slopes, ramps and stairs |
| [`robot.py`](robot.py) | G1 joints, motors and collision shapes |
| [`algorithm.py`](algorithm.py) | PPO with four critics and L2C2 |
| [`runner.py`](runner.py) | training loop, logging, saved models and ONNX export |
| [`scripts/`](scripts) | training, viewing, testing, code checks and a speed benchmark (its memory figure and recommended robot count leave out the simulator's memory) |
| [`colab/`](colab) | Colab notebook |
| [`cluster/`](cluster) | Killarney setup and job scripts |
