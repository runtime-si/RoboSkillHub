---
name: placing-with-yam
description: Carry an object, lower it to a world TCP release point, open the YAM jaws and withdraw. Use after a pick when the arm holds an object and the release point and transfer height are known, for example to place an apple or banana in a bowl.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: motion
  tags: [yam, transport, drop, release, place, gripper]
  hub:
    stage: execute
    embodiments: [yam_captured]
    arms: 1
    tasks: [pick-place]
    version: 0.3.0
    provenance:
      authors: [runtime-si]
gap:
  requires: {connector: [robot.set_gripper, robot.grasp_frame, robot.check_motion_path, robot.set_motion_scale]}
  allowed_tools: [robot.get_ee_pose, robot.go_to_pose, robot.set_gripper, robot.get_gripper, robot.grasp_frame, robot.check_motion_path, robot.set_motion_scale]
  required_inputs:
    release_point: Vec3
    travel_z: float
  produces_outputs:
    pose: Se3Pose
    release_pose: Se3Pose
    opening_before: float
    opening_after: float
    lost_at: string
    note: string
  exit_conditions:
    released: The measured opening increased from a nonzero gap and the arm completed withdrawal. The object's location remains unverified.
    slipped: The contact residual from the pick had disappeared after the lift, the carry or the descent. `lost_at` names the leg.
    not_released: The jaw readings showed no increase after the open command.
    unverified: A measured jaw reading was unavailable or the hand was already fully open or fully closed before release.
    rejected: A command reported failure. The note identifies the affected step.
  canonical_scripts:
    - yam_place: scripts/yam_place.py
  examples:
    - title: Carry a grasped object to the requested TCP point and read back the jaws
      path: examples/canonical_subgraph.json
---

# Placing with YAM

The selected arm carries the object with the wrist rotation read at entry,
unless `close_heading_deg` allows it to turn or lean (below).
`release_point` is the desired tool centre in world metres, with keys `x`,
`y` and `z`. The caller accounts for where the object sits in the fingers.
`travel_z` is the absolute world height for crossing and withdrawal.

The optional `contact_opening` comes from `grasping-with-yam`. If the jaws
have already closed back to this opening or below it after the lift or the
carry, the hand opens there and the result is `slipped`. A loss on the way
down gives the same result after the hand has opened and withdrawn.

The hand first moves to that height at its current XY, then across to the
target XY and down to the release height. The skill requests the full open
position and reads the jaws before and after the command. Withdrawal starts
at the measured release XY. The skill has no fixed wrist or fingertip offset.

Four optional inputs come from the pick and from the cameras. `hang_m` is how
far the object reaches below the TCP. `travel_z` is then the height of the
object's lowest point. `floor_z` is the surface it will land on, and keeps
the release high enough for the object to fit above it. `object_offset` moves
the hand so that the object's centre arrives over the release point.

`close_heading_deg` is the hand's present closing heading and `tilt_deg` the
lean to carry with, for example `carry_tilt_deg` of
`ranking-yam-grasps-from-points`. With the heading given, the arm's path query
is asked first, for that lean, then for further turns about the vertical and
more lean. If none is reachable, the object is set down where it was picked.

`carry_pose` and `release_pose` are full TCP poses, checked by the caller, that
replace the crossing, the descent and the turn search. Where they differ, the
hand carries the object on its lower finger, and `object_offset` does not
apply. Where they are the same, the hand crosses in that attitude and goes down
to `release_point`. `object_offset` then puts the object over that point: the
part across the closing axis, since the jaws centre it along that axis. After
the release this hand rises only if it is below `travel_z`. `hand_offset` is
where the hand really is, seen from where the arm reports it.

`held_offset` is the object's centre from the tool centre in the hand's own
frame, as `measuring-a-held-object-from-fixed-cameras` reads it after the
lift. With it the object as measured goes over `release_point`, in all three
ways of carrying: turned by the attitude the hand lets go with, it is taken
off the release point, also where `carry_pose` and `release_pose` differ. If
the arm cannot reach the poses moved that way, the caller's poses stand.
`object_offset` is then not used. An empty `held_offset` changes nothing.

`pose` is the last observed TCP pose. `release_pose` is the TCP pose just
before the open command, or an empty mapping if the carry failed. Openings
range from 0 (closed) to 1 (open), with -1 for an unavailable measurement.
On a rejected withdrawal, the release readings still describe the opening.

`released` reports jaw motion only. A fresh observation can show whether the
object rests in the bowl, slipped during transport or stayed in the fingers.
