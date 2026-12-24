---
name: clearing-the-view-with-yam
description: Open the YAM jaws, rise and send the arm home so that the overhead cameras see the table again, then wait for what it left behind to settle. Use when a target or container is not found because the arm hangs over it, and between two attempts of a pick and place loop before looking again.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: recovery
  tags: [yam, camera, occlusion, home, retry]
  hub:
    stage: recover
    embodiments: [yam_captured]
    arms: 1
    tasks: [pick-place]
    version: 0.1.0
    provenance:
      authors: [runtime-si]
gap:
  requires: {connector: [robot.set_gripper, robot.check_motion_path, robot.wait_steps]}
  allowed_tools:
    - robot.get_ee_pose
    - robot.get_gripper
    - robot.set_gripper
    - robot.check_motion_path
    - robot.go_to_pose
    - robot.go_home
    - robot.wait_steps
  required_inputs:
    clear_z: float
  produces_outputs:
    pose: Se3Pose
    moved_m: float
    still: int
  exit_conditions:
    cleared: The arm moved home, so the cameras can see something they could not see before.
    waited: The arm was home already, and time passed. Something that still moved may rest now.
    already_clear: The arm was home and has waited `patience` times. What the cameras miss is not hidden by this arm.
    rejected: The home command reported failure.
  canonical_scripts:
    - yam_clear_view: scripts/yam_clear_view.py
  examples:
    - title: Clear the view after a failed pick
      path: examples/canonical_subgraph.json
---

# Clear the cameras' view

The hand opens where it is, rises to the world height `clear_z` if it is below
it and the arm can reach that pose, and goes home. `settle_steps` (default 25
steps of 20 ms) lets an object that was dropped or bumped come to rest.

`moved_m` is how far the tool centre travelled. Under 0.03 m the arm was home
already, the skill only waits `wait_steps` (default 100, 2 s), and the exit is
`waited`. That is the time between two looks that should show the same scene.
After `patience` of them in a row (default 4) the exit is `already_clear`, so a graph can end the search. The count is the output
`still`, which the call site passes back in.

The jaws open first, so an object still in the fingers falls from the current
height. `grasping-with-yam` and `placing-with-yam` lower and release it
themselves on every exit where no command was rejected.
