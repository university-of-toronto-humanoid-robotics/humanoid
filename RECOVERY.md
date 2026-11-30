# G1 recovery policy

`G1-Recovery-Flat` is a simulation task for learning to get the 29-joint Unitree G1 from its back to a stable stand. Each episode starts on a flat MuJoCo plane. The policy acts through the robot's joint position actuators, and the robot can use its arms, torso, and legs in contact with the floor. The ROS 2 gantry in `mujoco_g1_walk_sim.py` is outside this training path.

## What this reuses

- `main` at `864890e` and the newer `origin/main` at `680a358` use a thin `training/scripts/train.py` wrapper over Unitree's trainer and MJLab task registry. The registry supplies environment and PPO configs to Unitree's trainer, which wraps parallel MJLab worlds for RSL-RL. The Unitree walking task rewards velocity tracking and a walking pose and penalizes abrupt actions and joint-limit violations. The competition tasks add terrain height maps, velocity and height commands, arm overrides, and foot-clearance rewards.
- `origin/kartik/rpl` at `0684f71` keeps the height-map locomotion interface for terrain-specific policies, adds contact and foothold terms, and includes student distillation. Existing flat, ramp, stair and obstacle weights target locomotion. Recovery has a different observation layout and trains from scratch.
- Both reference branches pin Unitree to `1425b15f73bd4095f0df53709d7c389c3eb9e790`. Its Python task registrations cover velocity and reference-motion tracking, including G1 variants. I found no ready-to-train G1 get-up task in that checkout. I also checked the public Unitree task sources and documentation. [Pinned Unitree task directory](https://github.com/unitreerobotics/unitree_rl_mjlab/tree/1425b15f73bd4095f0df53709d7c389c3eb9e790/src/tasks) · [Unitree MJLab](https://github.com/unitreerobotics/unitree_rl_mjlab)

The new task derives from Unitree's flat velocity config for its plane, full-body collision geometry, joint actuators, foot-ground sensor, and 50 Hz control loop. It uses Unitree's G1 PPO configuration with its own experiment name and the base MJLab runner. Existing locomotion configs and checkpoint code are untouched.

## Environment design

- **Reset.** Place the pelvis 0.105 m above the plane with a −90° pitch so the chest faces up. Start at the Unitree home joint angles with zero root and joint velocities. Each reset samples a world yaw uniformly. Gravity and ordinary collision response settle the robot into the floor. Training and evaluation use the same reset distribution. Terrain curriculum, external pushes, locomotion commands and domain randomization are disabled.
- **Observations.** Both the policy and value network see 99 values in the same order. These are body-frame linear and angular velocity, projected gravity, 29 relative joint positions, 29 relative joint velocities, 29 previous actions, pelvis height above the plane, and two foot-load flags. The velocity, joint, and action terms come from the Unitree task. Observations are clean simulation signals.
- **Actions.** Each policy step supplies 29 offsets around the standing home joint targets. RSL-RL clips the outputs to ±4, and Unitree's per-joint scales convert them to position targets. MuJoCo applies Unitree's existing actuator gains and effort limits. The policy controls the arms throughout.
- **Success.** The pelvis must be at least 0.68 m high, the pelvis and torso must each be within 20° of upright, both feet must carry at least 15 N of vertical ground reaction force, and pelvis linear and angular speeds must stay at or below 0.25 m/s and 0.5 rad/s. All conditions must hold for 0.5 consecutive seconds. Each world resets its hold counter independently.
- **Episode end.** Stable standing ends the episode successfully. An attempt that reaches eight seconds times out and begins again on its back. Low height, a horizontal torso and body-floor contact are valid states during the attempt. Success takes precedence when it lands on the timeout step.

| Reward term | Weight | Purpose |
| --- | ---: | --- |
| Pelvis height | +1.5 | Reward progress from reset height toward 0.80 m. The normalized term saturates at 1. |
| Upright pelvis | +1.0 | Reward alignment with vertical, scaled by height to limit reward for sitting upright near the floor. |
| Squared change in actions | −0.01 | Penalize abrupt target changes. |
| Soft joint limit deviation | −2.0 | Penalize movement past Unitree's soft joint limits. |
| Stable stand | +25 per success | Reward the full success condition once. The implementation accounts for MJLab's time-step scaling. |

## Train and evaluate

Run these commands from `training/` in an environment with the pinned dependencies listed below. Start with one PPO iteration on a single GPU to check the full training path before allocating more time.

```bash
python -m unittest discover -s tests -p test_recovery.py -v
python scripts/eval_recovery.py --zero-action --num-envs 2 --device cuda:0 --seed 42
python scripts/train.py G1-Recovery-Flat --env.scene.num-envs 32 --agent.max-iterations 1 --agent.logger tensorboard --agent.run-name recovery_smoke --agent.seed 1
python scripts/train.py G1-Recovery-Flat --env.scene.num-envs 256 --agent.max-iterations 2000 --agent.logger tensorboard --agent.run-name recovery_v1 --agent.seed 1
```

Evaluate the highest numbered checkpoint from the most recent `recovery_v1` run in Bash.

```bash
run_dir=$(ls -dt logs/rsl_rl/g1_recovery_flat/*_recovery_v1 | head -n 1)
checkpoint=$(find "$run_dir" -maxdepth 1 -name 'model_*.pt' | sort -V | tail -n 1)
python scripts/eval_recovery.py --checkpoint "$checkpoint" --num-envs 64 --device cuda:0 --seed 42
```

The evaluator counts exactly the first attempt per world. It prints success rate, timeout count, mean episode return, and mean time to stable standing among successes. Use the zero-action command with the same seed and world count for comparison. Training logs include MJLab's per-term rewards and success and timeout counts.

## Google Colab

1. Open a fresh Colab notebook, choose **Runtime → Change runtime type → GPU**, and run the following cell. For a private clone, use the authenticated clone cell from [the team's Colab notebook](training/colab/train_g1.ipynb) and set its branch to `experiment/zupaash/g1-recovery-policy`. The clone must include the recovery changes.

   ```python
   !nvidia-smi
   !git clone --branch experiment/zupaash/g1-recovery-policy --recurse-submodules https://github.com/university-of-toronto-humanoid-robotics/humanoid.git /content/humanoid
   %cd /content/humanoid/training
   %pip install mjlab==1.2.0 mujoco-warp==3.5.0 mujoco==3.5.0 warp-lang==1.12.0 rsl-rl-lib==5.0.1 wandb
   !python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
   ```

   To use local changes before they are published, run the following from the root of the recovery worktree to create a patch, upload `recovery.patch` to Colab, and run `!git -C /content/humanoid apply /content/recovery.patch` after cloning. The intent-to-add command makes new files visible to `git diff` without staging their contents.

   ```bash
   git add -N RECOVERY.md training/g1_comp/recovery.py training/scripts/eval_recovery.py training/tests/test_recovery.py
   git diff --binary --output=recovery.patch HEAD -- RECOVERY.md training/g1_comp/__init__.py training/g1_comp/recovery.py training/scripts/eval_recovery.py training/tests/test_recovery.py
   ```

2. Run the test, baseline, and training commands above in Colab by prefixing each line with `!`. Restart the Colab runtime and return to `/content/humanoid/training` if the runtime prompts for a restart after installation. Use one GPU. Reduce `--env.scene.num-envs` to 128 or 64 if the training run exceeds GPU memory.
3. Run the three checkpoint selection and evaluation lines above in a `%%bash` cell. Copy `training/logs/rsl_rl/g1_recovery_flat` to mounted Drive or download your checkpoint before the Colab runtime expires.

## Verification

- On Linux under WSL, all five recovery tests and all five existing route tests passed. The recovery integration test stepped two worlds in MuJoCo-Warp and checked the supine reset, 99-value observations, 29 actions, finite outputs, no immediate fall termination, and the timeout and automatic reset. It used a shortened timeout to keep the test fast.
- A separate native MuJoCo check found 2.53 mm minimum collision clearance at the supine reset and zero equality constraints in the scene. The existing training CLI recognized the recovery task and its launch options.
- The zero-action evaluation at seed 42 completed both full eight-second attempts with two timeouts and zero recoveries.
- The existing training entry point completed one PPO iteration on four CPU worlds and wrote a `model_0.pt` smoke checkpoint. The evaluator loaded it and completed one attempt, which timed out.
- No NVIDIA CUDA driver was available locally. Full training and learned recovery remain unverified.

## Planned activation

The current integration plan is for an operator to trigger the recovery policy after the robot has fallen and settled. This experiment starts from an already fallen pose. Fall handling, the manual trigger, and the handoff between controllers remain future integration work.

## Limitations and remaining work

This first experiment covers one body pose and flat ground. Random yaw changes heading only. Simulation provides exact pelvis height and root velocity and simplified rigid contacts. The standing test measures half a second of balance. Longer balance, varied fall poses, different surfaces and friction, repeatability across training seeds, and a transition to the existing locomotion controller remain open. The reward weights, actuator target range, and success thresholds are starting choices. A longer training run and rollout review are needed to judge them. This work is simulation only.

## For a student new to reinforcement learning

An **environment** is the task plus the simulator and its rules. Each **episode** starts with the robot on the floor. At each step the environment returns numbers describing the robot, such as its joint angles and which feet are touching with enough force. A neural network called the **policy** reads those observations and chooses joint targets. The physics simulator advances, and a **reward** gives the learning algorithm feedback about what happened.

The robot gets some credit for raising its pelvis and getting upright, so training has feedback even before the first complete recovery. The largest single reward comes after the robot stands steadily on both feet. **PPO** collects attempts in many simulated worlds and updates the neural network using their rewards. The **checkpoint** stores the learned network. During evaluation, we freeze that network and count how often it gets up. The zero-action baseline holds the default joint targets and gives us a comparison for what the network learned.
