---
name: grasping-with-wrist-depth
description: Pick up a ball, apple or other round tabletop object with a captured YAM gripper. Correct an off-center grasp with wrist depth at hover and on descent, then close and test the lift. Use when the fingers push the object away, the target rolls, or the final approach misses. 腕相机纠偏，抓球、苹果或合爪时容易被挤飞的圆形物体。
license: Apache-2.0
compatibility: requires gap>=0.1, numpy and scipy
metadata:
  category: grasping
  tags: [yam, grasp, pick, place, round, wrist, depth, visual-servoing, ball, fruit, apple, alignment]
  hub:
    stage: execute
    embodiments: [yam_captured]
    arms: 1
    version: 0.1.0
    tasks: [pick-place, grasp]
    provenance:
      authors: [runtime-si]
gap:
  requires: {connector: [robot.look, robot.check_motion_path, robot.grasp_frame, robot.set_gripper, robot.set_motion_scale, robot.wait_steps]}
  allowed_tools:
    - robot.look
    - robot.check_motion_path
    - robot.grasp_frame
    - robot.go_to_pose
    - robot.get_ee_pose
    - robot.set_gripper
    - robot.set_motion_scale
    - robot.get_gripper
    - robot.wait_steps
  required_inputs:
    target_obb: OrientedBoundingBox
    grasp_point: Vec3
    close_heading_deg: float
    hover_z: float
    lift_z: float
  produces_outputs:
    pose: Se3Pose
    opening: float
    opening_m: float
    closed_opening: float
    lift_m: float
    command: float
    contact_opening: float
    hand_point: Vec3
    hang_m: float
    object_offset: Vec3
    wrist_views: int
    wrist_fits: int
    wrist_shift: Vec3
  exit_conditions:
    possible_hold: The measured jaws retained a residual opening through lift. Verify the object visually.
    empty: The jaws closed on empty space.
    slipped: The residual opening narrowed or vanished during lift.
    unverified: The lift or opening readings were inconclusive.
    rejected: The connector reported an unsuccessful command.
  canonical_scripts:
    - yam_wrist_grasp: scripts/yam_wrist_grasp.py
  examples:
    - title: Correct the selected pinch and test the lift
      path: examples/canonical_subgraph.json
---

# Pick with wrist depth

Use this as the **grasp step** in a YAM pick-and-place graph. It moves the hand,
closes and lifts. Replace `grasping-with-yam` for this pick so the graph closes once.
With overhead images alone, the original skill is the matching implementation.

Pass `find_target.target_obb` from `locating-tabletop-targets`. The box has world
`center`, local half-lengths `extent` in metres and quaternion `orientation`.
Use the selected TCP `grasp_point`, `close_heading_deg`, `preshape`, `hover_pose`
and `lift_pose` from `ranking-yam-grasps-from-points`. Heights `hover_z` and
`lift_z` are absolute world metres. Keep the recipe's existing `support_z`,
`object_position`, `hand_offset`, closing and settling inputs when available.

The bound hand's `robot.look` supplies wrist optical poses, 3×3 intrinsics
and metric depth. The script fits the visible surface at hover and 36 mm
above the pinch, updating XY while keeping the selected height and heading.
Each missing or unusable depth view leaves the last estimate in place.
Long, thin, tilted and pre-centred picks retain the planned descent.

Route `possible_hold` to the existing carry or verification step. Pass
`contact_opening`, `object_offset` and `hang_m` to placement. Keep the
recipe's recovery paths for the other exits. `wrist_views` counts look calls,
`wrist_fits` counts usable measurements, and `wrist_shift` is the change to the
planned pinch in world metres. Two views and zero fits point to a depth or
registration problem. An object that slips after a centred lift may need
a different contact or carry strategy.

The 2026-12-23 calibration and physics comparisons used a simulated left YAM.
The hand-specific binding also supports a right wrist with its own registration.
