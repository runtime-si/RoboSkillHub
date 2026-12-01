---
name: running-two-arm-subgraphs-in-parallel-with-a-behaviour-tree
description: Runs one sequence of hub skills per arm at the same time under a
  behaviour-tree Parallel (py_trees semantics) - each branch's skills see a
  context whose robot.* calls are bound to that branch's arm_id, a step can
  hold a named shared region (staging area, handover point) as a mutex while
  it runs, and the Parallel ends when all branches succeed (policy all) or
  one does (policy one, the others are stopped at their next tool call), or
  fails as soon as one branch fails or waits too long for a region. Use when
  two arms each have their own chain of hub skills that should overlap in
  time and only meet in known shared zones; it predicts no clearance itself.
  The connector must keep a setpoint per arm (concurrent moves).
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: coordination
  tags: [bimanual, concurrency, behaviour-tree, mutex]
  hub:
    stage: execute
    embodiments: [any]
    arms: 2
    version: 0.1.1
    tasks: [bimanual]
    provenance:
      authors: [runtime-si]
      code: https://github.com/splintered-reality/py_trees/blob/devel/py_trees/composites.py
      upstream_license: BSD-3-Clause
gap:
  requires: {connector: [robot.describe_robot, robot.grasp_frame]}
  allowed_tools:
    - robot.get_observation
    - robot.describe_robot
    - robot.get_ee_pose
    - robot.get_gripper
    - robot.go_to_pose
    - robot.go_to_pose_cartesian
    - robot.move_to_joints
    - robot.open_gripper
    - robot.close_gripper
    - robot.grasp_frame
  required_inputs:
    branches: string
  produces_outputs:
    branch_routes: string
    branch_outputs: string
    first_done: int
    region_waits: int
  exit_conditions:
    all_succeeded: Every branch ran all its steps and each step ended on one of its success exits (policy all).
    one_succeeded: One branch finished all its steps on success exits; the others were stopped at their next tool call (policy one).
    branch_failed: A step ended off its success exits or raised; the other branches were stopped at their next tool call.
    region_timeout: A step waited region_timeout seconds for a shared region another arm held; the other branches were stopped.
    invalid: Fewer than two branches, two on one arm, an empty branch, an unknown policy or a skill that is not in the hub; nothing moved.
  canonical_scripts:
    - run_bt: scripts/run_bt.py
  examples:
    - title: Two arms, each its own chain of skills
      path: examples/canonical_subgraph.json
---

# running-two-arm-subgraphs-in-parallel-with-a-behaviour-tree

The tree is `Parallel(policy)[ Sequence(arm 0 steps), Sequence(arm 1 steps), ... ]`.
Each branch is `{"arm_id": a, "steps": [{"skill": name, "inputs": {...},
"region": "handover", "success": [...]}]}`; `region` and `success` are optional
(success defaults to the skill's example subgraph's `success_values`).

- A leaf is a hub skill's canonical `run`, in its own thread, with a context
  that injects the branch's `arm_id` into every `robot.*` call except the
  ones that take none (`robot.get_observation`, `robot.describe_robot`,
  `robot.wait_steps`).
- Parallel (py_trees `composites.Parallel`): ticked every `TICK = 0.02` s; the
  first FAILURE fails it; `all` = SuccessOnAll, `one` = SuccessOnOne. Running
  branches are stopped (py_trees' `stop(INVALID)`) by raising at their next
  tool call, so a move already sent finishes first.
- Region mutex (Birobot's dual-arm trees): a step with `region` holds that
  region's lock for its whole run; another arm's step on the same region
  waits up to `REGION_TIMEOUT = 30` s (a few of the YAM twin's longest single
  moves; a 0.4 m carry takes ~6 s).

It does not check the arms' clearance outside the regions: put every step that
enters the other arm's reach in a region, or use
running-two-skills-concurrently-on-two-arms (predicted capsule clearance per
move) where the paths cannot be split into zones. On a server that runs one
arm's move at a time (the YAM station's dual motion server) the branches
interleave move by move instead of overlapping.

## Checks

FakeContext unit tests
(`tests/bundles/test_running_two_arm_subgraphs_in_parallel_with_a_behaviour_tree.py`):
arm binding, SuccessOnAll, SuccessOnOne stopping the slow branch, a failing
branch stopping the other, the region mutex serialising two steps (and timing
out), the invalid inputs, and the arm-less tools not getting an `arm_id`.

**The connector needs per-arm setpoints.** Each branch sends blocking moves
from its own thread, so the connector must keep a separate setpoint (servo
law) per arm and advance both in one shared rollout tick. A connector with one
setpoint for both arms lets two concurrent moves overwrite each other: on
robosimstudio's stock servo (`robosimstudio_policy_agent/servo.py`, `move`
resets the one `self.law`) the arms were pulled towards the middle and their
fingertips touched (0.1 mm, 87 of 102 polls under 2 mm), both hovers timing out
12-34 cm short. A server that runs one arm's move at a time (the YAM dual
motion server) is safe too, but the branches then interleave move by move.

YAM station twin (cross-arm collisions on, the station's two cubes 0.55 m apart, each
arm picking its own and placing it 8 cm off, mesh gap polled every 20 ms):

| connector | run | route | placed | place error | contact polls (< 2 mm) | least arm gap | rollout steps |
|---|---|---|---|---|---|---|---|
| stock servo (one setpoint) | parallel | hovers timed out | 0/2 | - | 87/102 | 0.1 mm | - |
| dual servo (per-arm setpoints, shared tick) | parallel | all_succeeded | 2/2 | 0.6 / 0.6 mm | 0/29 | 404 mm | 645 |
| dual servo | one after the other | all_succeeded | 2/2 | 0.2 / 0.7 mm | 0/35 | 404 mm | 896 |

In parallel the two pick-and-places took 645 steps against 896 run one after
the other. The twin check also found `robot.wait_steps` being sent an
`arm_id` (fixed).

## Source

Tick semantics of py_trees (`py_trees/composites.py` Parallel / Sequence,
`py_trees/common.py` ParallelPolicy; BSD-3-Clause, `LICENSE.py_trees`),
re-implemented in a few lines on threads (py_trees is not a dependency); the
region mutex is the pattern of Birobot's `collaborative_handover.xml`
(Apache-2.0, no code copied).
