---
name: handing-over-with-synchronized-clamping
description: Hands a held object from one arm to the other with both hands
  closed on it at once - the receiver opens, comes in along its approach to
  the given grasp pose and closes while the giver still holds; only when the
  receiver's jaws read a hold does the giver open and back out, and the
  receiver's hold is checked again after that. Use for an in-air handover
  (from handing-over-between-arms' meeting pose) where a drop between the
  two grips is the main risk.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: manipulation
  tags: [bimanual, handover, grasp, gripper]
  hub:
    stage: execute
    embodiments: [any]
    arms: 2
    version: 0.1.0
    tasks: [pick-place, bimanual]
    provenance:
      authors: [runtime-si]
      code: https://github.com/muhammad-mahad/dual-arm-dlo-collision-avoidance/blob/main/simulation/demo_pick_cube.py
      upstream_license: MIT
gap:
  allowed_tools:
    - robot.get_gripper
    - robot.open_gripper
    - robot.close_gripper
    - robot.go_to_pose
    - robot.get_ee_pose
    - robot.wait_steps
  required_inputs:
    receiver_pose: Se3Pose
  produces_outputs:
    receiver_grip: float
    giver_grip: float
  exit_conditions:
    handed_over: The receiver closed on the object (jaws over 0.05), the giver then opened and backed out 6 cm, and the receiver still holds.
    receiver_missed: The receiver's jaws closed to empty; it opened and backed out, and the giver never opened (it still holds the object).
    dropped: The giver held nothing to begin with, or the receiver's jaws read empty after the giver let go.
    unreachable: The receiver's pre-grasp or grasp move was refused (routed or raised); nothing was released.
  canonical_scripts:
    - clamp_handover: scripts/clamp_handover.py
  examples:
    - title: Arm 0 hands to arm 1
      path: examples/canonical_subgraph.json
---

# handing-over-with-synchronized-clamping

Order (dual-arm-dlo-collision-avoidance's phases P12-P16, MIT, pattern only):
giver holds -> receiver opens, pre-grasp (6 cm back along its approach axis,
default its tool z), grasp, close -> receiver jaws > 0.05? else back out,
`receiver_missed` -> giver opens, backs out 6 cm along its tool axis ->
receiver jaws > 0.05? `handed_over` : `dropped`.

## Checks

FakeContext unit tests (`tests/bundles/test_handing_over_with_synchronized_clamping.py`)
with a fake two-arm robot: the giver opens only after the receiver closed;
a receiver miss leaves the giver holding; a slip after release is
`dropped`; an empty giver; a refused receiver move; bad arms. No twin run
(time).

## Limits

- The hold is read from the jaw opening only (no force); a grip on the very
  edge of the object passes.
- The receiver's grasp pose comes from the caller (handing-over-between-arms
  plans one).

## Provenance

The phase order of dual-arm-dlo-collision-avoidance
(`simulation/demo_pick_cube.py`, MIT); no code used.
