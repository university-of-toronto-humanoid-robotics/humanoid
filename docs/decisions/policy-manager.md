# Proposal: switching policies in walk_controller (walk ↔ recovery)

Status: **proposal**, for Rodean (`walk_controller`'s owner) and whoever trains the recovery policy.
Since 2026-12-08 `walk_controller` switches between two policies on operator request, for the stairs: `walk` and
`stairs` (parameters `stairs_policy_type`, `stairs_checkpoint`), `~/use_walk`, `~/use_stairs` and `~/policy` as below,
with no blend and no automatic switching. A recovery policy would be a third name on the same mechanism.
Author: Sujith. The operator console (`ros2_ws/src/teleop`) is built to use the interface below once it exists.

## Why

The rules give a smaller penalty to a fall the robot recovers from on its own ("falling over but managing to
self-right") than to one that needs people or the gantry. So we want the robot to switch from the walking
policy to a recovery policy when it is about to fall, or has fallen, and back to walking once it is up.

Today `walk_controller` runs one policy. When the pelvis tilts past `max_tilt` (0.5 rad since 2026-12-07; it was 1 rad) it goes to `damp`: the
motors go limp, and stay so until the node restarts.

## The main decision: switching happens on the robot

A fall takes a few hundred milliseconds. A command from the operator's laptop arrives late over Wi-Fi, or not at
all, so the robot decides by itself, in `walk_controller`'s 50 Hz loop. The operator can request a switch and
sees which policy is active, but a request is only a request: the robot refuses unsafe ones.

## States

```
 wait ──start──▶ stand ──▶ walk ◀──────────────── recovered (upright, still, for settle_time)
                            │  ▲                                  │
          auto trigger or   │  │ operator: ~/use_walk             │
          operator request  ▼  │                                  │
                          recover ─────────────────────────────────┘
                            │
       recover_timeout,     ▼
       or ~/stop, or     damp   (as today: limp, the last resort)
       /lowstate lost
```

- `walk` and `recover` each run a policy, loaded at start-up. Only one runs at a time.
- `damp` keeps today's meaning. A `damp` from `~/stop` (the operator's software stop) or from losing `/lowstate`
  stays final, as now. Only the "tipped over" case becomes `recover` instead of `damp`, when a recovery policy is
  loaded and `auto_recover` is on.
- If recovery doesn't get the robot upright within `recover_timeout`, or the robot falls again during it, the
  controller goes to `damp`.

## When to switch

**Walk → recover** (automatic, when `auto_recover` is on). Proposed, to tune in sim:

| Signal | From | Why |
|---|---|---|
| Tilt > `recover_tilt` (e.g. 0.6 rad) | pelvis IMU in `/lowstate` | Fast and reliable on the real robot |
| Tilt rate > `recover_tilt_rate` while tilt > a smaller angle | pelvis gyro | Catches a fall early, before it gets far |
| Pelvis height < `recover_height` (optional) | TF `odom → pelvis` minus the elevation map | Slower and noisier; a second check, not the trigger, so a deep crouch isn't mistaken for a fall |

**Recover → walk:** upright (tilt < `walk_tilt`), joints nearly still, and feet loaded for `settle_time`. Then the
usual `stand` → `walk` handover, so the walking policy starts from its standing pose.

**Operator requests:** `~/use_recover` (e.g. the robot is stuck against something and about to tip) and
`~/use_walk` (back to walking, refused unless upright).

## Interface (std messages only, no custom ones)

| Name | Type | What |
|---|---|---|
| parameters `policies.walk.type`, `.checkpoint` | (as today's `policy_type`, `checkpoint`) | The walking policy. Today's parameters keep working |
| parameters `policies.recover.type`, `.checkpoint` | | The recovery policy. None: no `recover` state, and behaviour is as today |
| parameter `auto_recover` | bool, default **false** on the robot | Switch automatically. Off until it's been tested in sim and on the gantry |
| `~/state` | `std_msgs/String`, latched | As today, plus `recover` |
| `~/policy` | `std_msgs/String`, latched | The active policy and why, e.g. `recover (auto: tilt 0.71 rad)` |
| `~/use_walk`, `~/use_recover` | `std_srvs/Trigger` | Operator requests; the response says if it was refused and why |
| `~/auto_recover` | `std_srvs/SetBool` | Turn automatic switching on or off from the console |

## Switching without a jolt

- **Blend.** Over `blend_time` (about 0.2–0.5 s), ramp the motor targets and gains from the old policy's to
  the new one's, so the motors don't jump.
- **Reset the new policy's memory:** last actions, gait phase, observation history.
- **Same robot interface.** Each policy may have its own observations, gains and default pose. The controller
  builds each one's inputs, as `walk_policy.py`'s `POLICY_TYPES` already does for the flat and height-map walkers.

## Testing

1. In sim: a scenario that trips the robot (a push, or an obstacle), with `on_fall: respawn` kept as the fallback
   when recovery fails. Measure how often it gets up, and how long it takes.
2. Trigger tuning: log tilt, tilt rate and pelvis height through normal walking, crouching and falls, so the
   thresholds catch falls without firing on normal motion.
3. On the real robot, on the gantry first, with `auto_recover` off, then on.

## Open questions

- From the recovery policy's owner: its observations, actions, gains and default pose; which fall poses it covers
  (front, back, side); whether it also softens the fall or only gets up.
- From Rodean: does this fit `walk_controller`, or should a separate node own the switching?
- From the team: should the console be allowed to turn `auto_recover` off during a trial?
