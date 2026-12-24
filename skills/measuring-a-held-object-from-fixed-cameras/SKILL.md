---
name: measuring-a-held-object-from-fixed-cameras
description: Measure where a lifted object sits in a YAM hand from the fixed overhead RGB-D cameras, as a vector in the hand's own frame, by matching the ends that stick out beside the fingers with the object's surface as it was seen before the pick. Use when an object has been picked and lifted and should land where it is aimed, for example a fruit in the middle of a bowl, a cup into a cup or a block on a block, and it may have slid in the hand.
license: Apache-2.0
compatibility: requires gap>=0.1, numpy
metadata:
  category: perception
  tags: [rgb-d, in-hand, held-object, offset, regrasp, yam]
  hub:
    stage: verify
    embodiments: [yam_captured]
    arms: 1
    version: 0.1.0
    tasks: [pick-place, stacking, nesting]
    provenance:
      authors: [runtime-si]
      paper: "RESET, stack_cups controller (axis, held_offset, measure_held), https://github.com/ZainZh/RESET: the fresh look after the lift is theirs; reimplemented for fixed cameras, no code copied"
gap:
  requires: {connector: [robot.grasp_frame, robot.wait_steps]}
  allowed_tools:
    - robot.get_observation
    - robot.get_ee_pose
    - robot.get_gripper
    - robot.grasp_frame
    - robot.wait_steps
  required_inputs:
    appearance_json: string
    points_json: string
    hand_point: Vec3
    close_heading_deg: float
  produces_outputs:
    held_offset: Vec3
    object_offset: Vec3
    source: string
    shift_m: float
    along_pads_m: float
    height_m: float
    turned_deg: float
    sides: string
    seen_points: int
    centre: Vec3
    carried_centre: Vec3
    seen_offset: Vec3
    reason: string
  exit_conditions:
    measured: Both ends of the object were seen beside the fingers, and held_offset is the camera's.
    partial: One end was seen. held_offset is the camera's for that end, with the object's length taken from before the pick.
    unseen: Too little of the object was in view, or what was seen lay further off than gate_m. held_offset is empty and object_offset is the one given.
    within_error: The object was seen less than least_shift_m along the pads from where the pick left it, which the look cannot tell from no shift. held_offset is empty, object_offset is the one given, and seen_offset is what the look said.
  canonical_scripts:
    - measure_held: scripts/measure_held.py
  examples:
    - title: Measure a held object once after the lift
      path: examples/canonical_subgraph.json
---

# Measure a held object from the fixed cameras

After a pick, a place step knows where the object is in the hand only from
what was seen before the hand came down. The hand may have stood a few
millimetres off, the object may have been pushed while the jaws closed, and
it may have slid in the lift. This skill looks once more after the lift and
says where the object is now, so the place step can put the object, not the
hand, over the release point.

## What it can see

A camera above the table sees the back of the hand, not what is between the
fingers. On a real YAM station (2026-12-23, hardware photo of a mango carried by the left
arm) only a strip of the mango showed beside the wrist. So the skill does not
try to see the whole object. It takes

- `points_json`, the object's surface from `locating-tabletop-targets` before
  the pick,
- `hand_point`, where the hand closed (`grasping-with-yam`),
- `close_heading_deg` and `tilt_deg`, the pick's grasp frame,
- `object_offset`, the object's centre from the hand as the pick took it,
- `grasp_point`, where the pick aimed the jaws (`ranking-yam-grasps-from-points`),

carries that surface along with the hand as if it were held rigidly, and then
moves it along the finger pads and in height until its ends meet the ends of
what is seen now beside the fingers. Along the closing axis nothing is
measured: the jaws centre the stretch they close on. What is kept along that
axis is how far the object's middle lies from that stretch, from `grasp_point`.
A banana's middle is not between the pads that hold one part of it.

It fits objects whose colour differs from the gripper's and that reach out
past the 38 mm wide pads on at least one side: a mango, a banana, an apple, a
cup held by its rim. A marker pen held upright shows nothing beside the
fingers and always ends `unseen`. An object of the gripper's own colour is
told from the fingers only by where the jaws are, which is as good as the
arm's report of the hand.

## Inputs and outputs

`appearance_json` is the target's description for `locating-tabletop-targets`;
only its `colors` are used. `hand_offset` is where the hand really is, seen
from where the arm reports it, as in the pick and the place. `support_z`
leaves out what lies on the table. `gate_m` (0.04) is how far from the
rigidly held object a point may lie and still count. `settle_steps` waits
before the look. `least_shift_m` (0.010) is the smallest move along the pads
that is passed on, see "When the look is not taken up".

`held_offset` is the object's centre from the tool centre, in the hand's own
frame (the frame of the TCP rotation `robot.get_ee_pose` returns). Turned by
the hand's rotation at the release it is the world vector from the hand to
the object there, at any attitude. `placing-with-yam` takes it as
`held_offset`. `object_offset` is the same vector in world axes at the moment
of the look, object minus hand, the sign `grasping-with-yam` uses (RESET's
`held_offset` is hand minus object).

Because the hand in that vector is the arm's own report corrected by
`hand_offset`, and the place step commands the arm through the same
correction, an error in `hand_offset` cancels: the object is put where the
camera saw it should go.

`along_pads_m` and `height_m` are how far the object moved from where the pick
left it, `turned_deg` how far its long axis turned about the vertical (only
with both ends in view and a long outline, else 0), `sides` which ends were
seen, `source` where the result comes from (`camera`, `camera, one end` or
`grasp`). `centre` is the object's centre in the world as the look has it,
`carried_centre` the same had it not moved in the hand since the pick, and
`seen_offset` what the look said when it was not taken up.

## When the look is not taken up

Two exits leave the pick's estimate standing. `held_offset` is then empty and
a place step given an empty `held_offset` does what it did before this skill
existed. All four exits go to the place step.

- `unseen`: too little of the object shows beside the fingers, or what shows
  lies further off than `gate_m`.
- `within_error`: the look puts the object less than `least_shift_m` along the
  pads from where the pick left it. In the twin the look itself was off by
  about 4 mm with both ends seen and up to 10 mm with one end, which is as
  much as the pick's own estimate is off when nothing slid (see Evaluation).
  A smaller reading is as likely the look's error as a slide.

Seen so far, in what it did not handle:

- The arm's forearm covers one end: `partial`. With one end the reading ran 5
  to 10 mm long in the twin, since the object's hidden end is taken from
  before the pick.
- The object turned in the hand: the two ends disagree, `reason` says by how
  much, and the offset is their mean.
- A second object of the same colour within `gate_m` of the hand is taken for
  part of the held one.
- An object that slid far enough to hang by its end is usually lost in the
  carry. The look says where it is and does not hold it better.

## Evaluation

Simulation only (captured twin of a real YAM station, 15 N per finger, random layouts, the
arm arriving as the station's does). Nothing of this skill has run on a robot. Dated
2026-12-23; the runs are `pair-plain`, `pair-measure`, `slip-plain`,
`slip-measure` and `final-fruit2*`.

- Nothing slid, 16 starts each of apple, banana, ring and pen (`train/1..16`):
  the same starts were done with and without the look (15, 1, 16 and 16 of
  16). Of 66 looks, 39 ended `within_error`, 23 `unseen`, 4 were taken up. The
  pick's estimate was a median 4 mm off for the apple and 10 mm for the
  banana, the look's own 5 and 9 mm.
- The object moved 15 mm along the pads after the grasp, same starts: the
  look was taken up in 11 of 17 apple looks, 11 of 20 banana looks, 13 of 34
  ring looks and none of 17 pen looks. Where it was, the centre the place went
  by was nearer the truth every time (35 of 35). Median release from the aim:
  apple 19.7 mm without the look and 7.0 mm with it, banana 23.7 and 14.8 mm,
  pen and ring unchanged. Starts done did not rise: apple 9 without and 8
  with, banana 3 and 2, pen 6 and 6, ring 1 and 1. The bowl forgives 15 mm,
  and most of what failed was lost in the carry.
- Two fruits into one bowl, 20 new starts (`holdout/100..119`): 20 of 20 with
  the look and 20 of 20 without.

So the look pays where the release has to be closer than the pick's own 4 to
10 mm and the object can slide: a cup into a cup, a block on a block. No such
scene was run. The 15 mm is a value chosen for this test, not a measured slide
of any robot.

Unit tests: `tests/test_measure_held.py` (synthetic frames).
