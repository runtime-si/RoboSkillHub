---
name: generating-jerk-limited-trajectories-to-a-release-state
description: Plan a time-optimal, jerk-limited joint trajectory (Ruckig) from the arm's current joints to a target state - a position, and optionally the velocity and acceleration to arrive with, such as the release state of a toss - under per-joint velocity, acceleration and jerk caps, sampled at the control period as a waypoint trajectory and as joint-stream tracks, optionally executed. Use when a joint move must be fast but smooth, or must reach a joint state while still moving.
license: MIT
compatibility: requires gap>=0.1; python package ruckig (pip install ruckig)
metadata:
  category: motion
  tags: [trajectory, jerk-limited, time-optimal, ruckig, joint-space, release]
  hub:
    stage: plan
    embodiments: [any]
    tasks: [pick-place, toss]
    version: 0.1.0
    provenance:
      code: https://github.com/pantor/ruckig/tree/4b30fdc
      upstream_license: MIT
gap:
  requires: {connector: []}
  allowed_tools:
    - robot.get_observation
    - robot.execute_trajectory
  required_inputs:
    target_joints: JointState
  produces_outputs:
    duration_s: float
    waypoints: int
    trajectory: Trajectory
    detail: string
  exit_conditions:
    planned: Ruckig found the trajectory; trajectory (waypoints at control_dt) and tracks ({arm_id - positions per control step}, the form robot.stream_dual takes) are set; nothing moved.
    executed: As planned, and the trajectory was run with robot.execute_trajectory (waypoint_dt_s = control_dt).
    not_feasible: A target velocity is over its joint's cap, the inputs are inconsistent, or Ruckig returned an error; detail says which. Nothing moved.
  canonical_scripts:
    - jerk_limited_trajectory: scripts/jerk_limited_trajectory.py
  streaming: false
---

# generating-jerk-limited-trajectories-to-a-release-state

A wrapper around [Ruckig](https://github.com/pantor/ruckig) Community Version (Berscheid &
Kroeger, RSS 2021, MIT). It runs Ruckig's offline `calculate()` once, then samples
`Trajectory.at_time()` at every control period.

## Inputs

| input | default | meaning |
| --- | --- | --- |
| `target_joints` | - | target positions [rad] |
| `target_velocity`, `target_acceleration` | 0 | state to arrive in (a release state when non-zero) |
| `start_joints` | read from `robot.get_observation` | start positions; the arm is assumed at rest |
| `speed_fraction` | 0.25 | scales the default caps below |
| `max_velocity` / `max_acceleration` / `max_jerk` | caps x fraction | per-joint overrides |
| `control_dt` | 0.02 | sampling period [s] |
| `execute` | false | run the trajectory with `robot.execute_trajectory` |

Default caps at fraction 1, from the YAM high-speed draft:

- velocity: 6 rad/s on joints 1-3, 18 rad/s on joints 4-6
- acceleration: 15 rad/s^2 on joints 1-3, 40 rad/s^2 on joints 4-6
- jerk: ten times the acceleration caps. This is an assumption; no YAM jerk figure is published.

At the default fraction of 0.25, joints 1-3 are capped at 1.5 rad/s, the station's fastest
`--speed`. The station today streams at 0.25 rad/s. Pass `max_velocity` to match a
station started at another speed.

## Measured (CPU)

200 random YAM moves, each joint moving up to 60 % of its half range. Mean duration per method:

| method | fraction 0.25 | fraction 1.0 |
| --- | --- | --- |
| this skill (Ruckig, v/a/j-limited) | 1.134 s | 0.614 s |
| cubic smoothstep at the same v/a caps (unbounded jerk at the ends) | 1.215 s (1.07x) | 0.618 s (1.00x) |
| quintic minimum-jerk at the same v/a/j caps | 1.278 s (1.12x) | 0.723 s (1.18x) |
| straight line at the velocity cap (step acceleration, not executable) | 0.634 s | 0.164 s |

The hub's other route is linear waypoints streamed one per control step, or the
station's own rate-capped move (0.25 rad/s, at least 8 s). Neither sets the
acceleration or jerk at all. A release state works too: 0.6 rad on joint 2, arriving at
1.5 rad/s, takes 0.410 s at fraction 1.

## Limits

- The start is taken at rest. Pass the reading's velocity yourself if the arm is moving.
- No collision checking. The path between the endpoints is whatever the jerk-limited
  profile gives in joint space.
- Needs `ruckig` installed in the node's environment. The tests skip without it.
