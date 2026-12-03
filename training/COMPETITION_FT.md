# Competition route PPO fine-tuning

`Competition-FT` fine-tunes a **five-map, 3,679-observation student** on the
competition CAD course. It loads a `student_*.pt` BC/DAgger actor into the same
CNN/transformer/MLP, adds a Gaussian action distribution and a new critic, and
uses RSL-RL PPO. It does not load a teacher MLP or a depth student.

The route comes from `evaluation/mobility_route.json`. A batched command term
chooses a supported start near a route waypoint, balances six course regions,
and samples outbound or return travel. About 30% of starts have a wide heading
error and use a turn-first command; the others start roughly along the route.
Resets are screened using foot-sized height samples and map clearance. These
checks do **not** prove full-body clearance.

The training command follows the same CAD path and uses the evaluator's
door/stair/ramp cruise speeds. It is a GPU-batched approximation of the Python
`RouteFollower`; the latter also filters measured velocity. Evaluate the full
route separately before selecting a policy.

## Train

From `training/` in the native environment, for a short CPU smoke test:

```bash
python scripts/train_competition_ft.py \
  --init-student models/RPL/student/dagger/student_v4_2500.pt \
  --device cpu --num-envs 2 --iterations 1 --rollout-steps 4 \
  --mini-batches 1 --save-every 1 --logger tensorboard --run-name smoke
```

For a GPU experiment, use `notebooks/train_competition_ft.ipynb` in Colab. Its
first three cells load the selected branch, install the existing pinned
dependencies, and mount Drive. The options cell selects a student or a PPO
checkpoint. The run writes directly to
`MyDrive/humanoid/logs/rsl_rl/competition_ft/<date>_<run-name>/`.
Start with a modest environment count and scale it after observing GPU and
system memory: course geometry, contacts, and map probes cost more than flat
ground. The v4 checkpoint is currently local; upload it to Drive or add it to
the source branch before running Colab.
The course reserves 2048 constraint rows per world (`sim.njmax`); the inherited
1500 caused repeated `nefc overflow` warnings during a 2048-environment run.
Increasing this capacity also increases GPU memory use, so recheck memory when
scaling the number of environments.

`--resume-ppo` loads **actor, critic, and optimizer** from an RSL-RL
`model_<N>.pt` checkpoint and performs `--iterations` additional updates in a
new run directory. `--init-student` starts a new critic and optimizer. PPO
checkpoints are for resuming training. The script also exports the final actor
as `student_<N>.pt` for the existing evaluator. Convert an intermediate model:

```bash
python scripts/export_competition_ft.py \
  logs/rsl_rl/competition_ft/RUN/model_199.pt
```

Then evaluate against the complete course:

```bash
python scripts/eval_student_course_route.py \
  --checkpoint logs/rsl_rl/competition_ft/RUN/student_199.pt \
  --map-mode corrupted --viewer viser
```

## Reward design

The task retains the rough height-map environment's fall, orientation, torso
motion, foot clearance/slip/landing, joint, action-rate, and other stability
terms. It adds a body-to-terrain contact penalty for torso and arm links,
excluding foot contacts. Training keeps friction, encoder-bias, and COM
randomization. The noisy five-map student observation remains unchanged.

| Course-specific term | Weight | Why | Main failure mode to watch |
| --- | ---: | --- | --- |
| Planar velocity tracking | +5 | Follow route commands while allowing vertical stair motion. Replaces the inherited tracker, which also penalized `2 × v_z²`. The `exp(−error) − 1` form has zero reward for perfect tracking. | May favour walking in place if used alone; route progress counters this. |
| Yaw tracking | +5 | Retain yaw and torso angular-rate tracking, but centre its maximum at zero to avoid a survival-time bonus. | Large errors can dominate when a turn is difficult. |
| Time cost | −1.5 | Offset the inherited posture and gait bonuses (at most +1.5/s) so standing longer is not inherently profitable. | Too large a cost can encourage rushing. |
| Signed along-route progress | +5 | Reward actual movement toward the assigned target; backward travel is negative. | A shortcut could increase projected progress; the walls, cross-track term, and waypoint endpoint constrain it. |
| Segment arrival | +500 | One-time reward at the target waypoint; the term is multiplied by the 0.02 s control step, giving +10 on arrival. | Overweighting it can cause unsafe rushing. |
| Cross-track distance | −0.5 | Discourage leaving the route without forcing exact centreline motion. | Too much weight would discourage detours around obstacles. |
| Torso/arm terrain contact | −2 | Discourage leaning on course walls and rails; feet are excluded. | Penalizes legitimate arm contact if manipulation is later added. |

Mjlab multiplies reward terms by `step_dt`. The progress term is metres per
second so its weighted episode sum is approximately `5 × net metres` when the
agent stays on the route. Because the route task changes the reward, this is an
experimental fine-tune, not a guarantee of preserving all prior behaviours.
The critic sees the environment's existing privileged critic observations;
the actor sees only the student observation group.

**Why these choices:** Potential-based progress shaping is a principled way to
avoid some reward-shaping traps; see [Ng, Harada and Russell (1999)](https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf).
The implementation uses signed local arc-length change with a one-way route
phase, which is an engineering approximation rather than a formal invariance
guarantee. PPO's clipped updates motivate a conservative 1e-4 learning rate
and 0.005 target KL; see [Schulman et al. (2017)](https://arxiv.org/abs/1707.06347).
Massively parallel locomotion can require tuning rollout size and task
difficulty rather than simply increasing the robot count; see
[Rudin et al. (2022)](https://proceedings.mlr.press/v164/rudin22a.html).

## Selecting a policy

Watch `route_success/all` and the per-region, per-direction route success logs.
Check falls, cross-track error, velocity tracking, contacts, and whether the
policy stops near stairs. Compare identical start points and seeds on the full
course with the source student. Also recheck isolated ascend, descend, ramps,
obstacles, and flat terrain for forgetting. A successful one-update smoke test
only verifies the training and checkpoint plumbing; it says nothing about
course completion or physical-robot reliability.
