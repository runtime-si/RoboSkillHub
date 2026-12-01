---
name: executing-two-arm-plans-with-a-temporal-plan-graph
description: Runs two arms' timed joint plans so that each arm goes at its
  own pace and waits only where its path actually crosses the other's -
  APEX-MR's Temporal Plan Graph - each plan resampled into nodes, a
  cross-arm edge wherever one arm's node collides (YAM sphere model, from
  inserting-pauses-to-resolve-two-arm-conflicts / tools/yam-spheres) with
  the other arm's earlier nodes ("start only after the other has passed"),
  and two threads executing robot.move_to_joints node by node, waiting on
  those edges. Use when two timed plans that are collision-free as planned
  (from inserting-pauses-to-resolve-two-arm-conflicts or a dual-arm planner)
  run on real arms whose speeds drift, so the timing alone no longer keeps
  them apart.
license: MIT
compatibility: requires gap>=0.1
metadata:
  category: execution
  tags: [bimanual, tpg, execution, collision, scheduling, apex-mr]
  hub:
    stage: execute
    embodiments: [yam]
    arms: 2
    version: 0.1.0
    tasks: [bimanual]
    provenance:
      authors: [runtime-si]
      code: https://github.com/intelligent-control-lab/APEX-MR/blob/46a9448/src/tpg.cpp
      upstream_license: MIT
      paper: arXiv:2503.15836
gap:
  allowed_tools:
    - robot.move_to_joints
  required_inputs: {}
  produces_outputs:
    n_edges: int
    min_clearance_m: float
  exit_conditions:
    both_done: Both arms executed every node; waits / wait_s say how often and how long each waited on a cross-arm edge.
    dependency_timeout: An arm waited wait_timeout (20 s) on one edge, a move was refused, or the TPG could not be built (one arm's plan ends in the other's way).
    collision_edge_violated: At a node the two arms' spheres came within margin anyway (the edges did not cover it); that arm stopped.
    start_collision: The two plans' first configurations already collide.
  canonical_scripts:
    - run_tpg: scripts/run_tpg.py
  examples:
    - title: Two arms reaching towards the middle
      path: examples/canonical_subgraph.json
---

# executing-two-arm-plans-with-a-temporal-plan-graph

## What it does

`trajectory_a` / `trajectory_b` (`{times, joints}`, inserting-pauses'
format) are resampled every `dt` (0.1 s) into nodes. For each node of one
arm, the other arm's nodes at earlier time steps are scanned: wherever they
collide (sphere clearance under `margin`, 10 mm) and then stop colliding, an
edge requires the other arm to have reached the first node past the
collision before this node starts (APEX-MR's `findCollisionDeps`, one_robust
variant). With `execute` (default) two threads step through their nodes
with `robot.move_to_joints`, each waiting only on its incoming edges;
`execute: false` returns the graph (`edges`: [arm, node, other arm, node]).

## Checks

FakeContext unit tests (`tests/bundles/test_executing_two_arm_plans_with_a_temporal_plan_graph.py`):
no edges for apart arms, edges and waits for crossing plans executed by a
fake two-arm robot with one slow arm (never closer than the margin), a start
collision, a refused move, graph-only mode.

**Speed drift** (`python -m tests.bundles._tpg_eval`, CPU, inserting-pauses'
30 crossing tasks: each arm home -> a reach into the shared middle -> home in
4 s, made collision-free as timed by inserting-pauses first; each arm then
runs at a random 0.6-1.4x of its planned speed): 19 of 29 tasks have
cross-arm edges (median 3). Executed by time alone, 9 of 19 collide; with
the TPG 0 of 19, no deadlock, median makespan 5.44 s (time-indexed 5.22 s,
one arm after the other 8.69 s), median total wait 0.28 s. One task was
unresolved by inserting-pauses and one had an arm ending in the other's way;
both were skipped.

## Limits

- The input plans must be collision-free as timed; a plan that collides at
  the same time step gives a cycle (wait on each other). Run
  inserting-pauses-to-resolve-two-arm-conflicts first.
- Node-to-node `robot.move_to_joints` (0.1 s steps); APEX-MR's shortcutting
  and its action dependency graph (ADG) across tasks are not ported.
- No twin run.

## Provenance

APEX-MR `src/tpg.cpp` (`TPG::init`, `TPG::findCollisionDeps`) and
`include/tpg.h`, MIT (LICENSE.apex-mr); the header of `scripts/run_tpg.py`
lists the changes.
