---
name: grasping-with-yam
description: Pick up a tabletop object with a captured YAM arm, close the parallel jaws incrementally and measure jaw opening through a test lift. Use for pick and place once the grasp point and closing direction are known, before carrying a fruit or a block to a bowl or bin.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: grasping
  tags: [yam, gripper, grasp, pick, lift, feedback]
  hub:
    stage: execute
    embodiments: [yam_captured]
    arms: 1
    version: 0.2.0
    tasks: [pick-place, grasp]
    provenance:
      authors: [runtime-si]
gap:
  requires: {connector: [robot.check_motion_path, robot.grasp_frame, robot.set_gripper, robot.set_motion_scale, robot.wait_steps]}
  allowed_tools:
    - robot.check_motion_path
    - robot.grasp_frame
    - robot.go_to_pose
    - robot.get_ee_pose
    - robot.set_gripper
    - robot.set_motion_scale
    - robot.get_gripper
    - robot.wait_steps
  required_inputs:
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
  exit_conditions:
    possible_hold: The TCP rose with a residual jaw opening that persisted through the lift. Visual confirmation can tell whether the intended object came along.
    empty: The jaws settled closed during the grasp.
    slipped: The jaws narrowed during lift or lost their residual opening.
    unverified: Jaw feedback was unavailable, inconclusive, or the TCP did not rise.
    rejected: The connector reported an unsuccessful command.
  canonical_scripts:
    - yam_grasp: scripts/yam_grasp.py
  examples:
    - title: Check the jaw through one pick
      path: examples/canonical_subgraph.json
---

# Pick and test-lift with a YAM arm

The same script binds to either hand. Supply the desired **TCP** position
`grasp_point` as world coordinates `{x, y, z}` in metres. `hover_z` and
`lift_z` are absolute world heights for approach and lift. The hand's
`grasp_frame` converts the horizontal closing direction `close_heading_deg`
and optional `tilt_deg` (default 0) to the wrist rotation. It also reports
the jaw stroke used to convert fractional opening to metres.

`preshape` sets the initial opening (default 1, fully open). Jaws measured
within `preshape_slack` of it are left as they are, which saves the time of
the command. The defaults
follow our planner's `grasp_with_regrasp` helper. It uses four closing increments
(`close_steps`) and two readings per increment, each after ten `settle_steps`.
A residual of more than `contact_m` (default 0.002 m) above the command in
both readings suggests contact. The script keeps the last jaw command and
lifts to compare the openings. The measurements describe the hand. A fresh
view can establish the object's identity and position.

`pose` reports the final TCP pose. `lift_m` measures its vertical travel
from closure. `command`, `closed_opening` and `opening` are the last requested
opening and the readings before and after lifting, from 0 closed to 1 open.
`opening_m` scales the final reading by the stroke. Missing jaw readings
use -1. A rejected motion can return before closure or lift.

For a possible hold, pass `contact_opening` to `placing-with-yam`. This is
the closing command plus the contact residual as a fraction of the stroke.
It lets the place step report loss of contact during transport.

`hand_point` is the measured TCP at closure, empty before that. With the
height of the surface under the object as `support_z`, `hang_m`
says how far the object reaches below the TCP. With its measured centre as
`object_position`, `object_offset` is that centre seen from the hand at
closure. The place step uses both to cross a rim and to centre the object.
With `arrive_m`, a descent that ended further than this from `grasp_point` is
aimed again by what it was off, up to `corrections` times. The real station
does not finish a move whose correction would dip below its floor, so a hand
sent to 4 to 15 mm above the table otherwise closes 10 to 17 mm too high. The
new aim stays at least `lowest_m` above `support_z`. If the arm cannot reach
it, the jaws close where they stand.
`hover_pose` is a full TCP pose over the object to come down from, in place of
the upright hand at `hover_z`. Joints that stop short of their goals leave a
hand that comes straight down 10 to 17 mm high. From a hand tipped 10 degrees
towards its base it ended within 4 mm of the asked height (twin, 16 starts).
`centre_pose` is a full TCP pose around the object, a quarter turn off the
pinch, and `centre_opening` the opening to close to there before the jaws open
again for the pinch. It centres a round object along the pads. The jaws do that
along their closing axis by themselves. The pinch is then made where the hand
stands, without aiming again at `grasp_point`.
`lift_pose` is a full TCP pose to lift to in place of `lift_z`. A hand that
pitches while it lifts carries the object on its lower finger, which holds
objects too heavy for the friction of the jaws. Take it from
`ranking-yam-grasps-from-points`.
`hand_offset` is where the hand really is, seen from where the arm reports it,
for example from a hand-eye check. It applies to every commanded pose.
`motion_scale` slows the lift, and the carry until the place step resets it.

Seen in simulation on 2026-12-23, 15 N per finger: a pen 16 mm thick that lay
on the table ended 7 of 21 pinches in `possible_hold` in the pick and place loop
(three different starts), and 0 of 9 after the object had been moved on purpose.
Standing up it did so in 307 of 316.

Every exit but `possible_hold` and `rejected` ends above the grasp with open
jaws. If the reading suggests that something is still between the fingers,
the hand first goes back down, so the object is set down and can be found.
