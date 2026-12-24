---
name: selecting-a-yam-grasp
description: Select a reachable top-down grasp for a YAM pick and place. Use when choosing between proposed stations along a block, handle or fruit and the equivalent reversed closing direction with the arm's own path query.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: grasping
  tags: [yam, pick, place, grasp, reachability]
  hub:
    stage: select
    embodiments: [yam_captured]
    arms: 1
    tasks: [pick-place, grasp]
    version: 0.1.0
    provenance:
      authors: [runtime-si]
gap:
  requires: {connector: [robot.grasp_frame, robot.check_motion_path]}
  allowed_tools: [robot.grasp_frame, robot.check_motion_path]
  required_inputs:
    positions_json: string
    close_heading_deg: float
    hover_z: float
    lift_z: float
  produces_outputs:
    grasp_point: Vec3
    close_heading_deg: float
    reason: string
  exit_conditions:
    selected: The arm reports a reachable approach, descent and lift for this candidate.
    none_reachable: No candidate was available or the arm found no reachable path.
  canonical_scripts:
    - yam_select: scripts/yam_select.py
  examples:
    - title: Select the first reachable station and jaw direction
      path: examples/canonical_subgraph.json
---

# Choose a YAM grasp

`proposing-short-axis-grasps` supplies ordered world TCP points encoded in `positions_json`
in metres and the jaw closing direction `close_heading_deg`. Each point
has x, y, z coordinates. The same two absolute heights `hover_z` and
`lift_z` apply to selection and to `grasping-with-yam`.

For a vertical approach, reversing the direction swaps the two parallel
fingers while preserving the grasp axis. The arm supplies the rotation for
each heading. The path query uses the current hand state. It predicts
reachability, without moving the arm or testing contact with the object.
