---
name: seating-an-upright-object-along-the-pads
description: Move a pinch on a thin upright object (a marker, a peg, a bottle neck) along the finger so that the object sits on the middle of the pads and not at the fingertips, and report how far the hand may then stand off either way along its lean. Use when a grasp has been chosen and not yet made and the hand leans to reach, when the arm may stand a centimetre from where it reports, or when an upright object held by its end slips or is missed with the jaws shut on nothing.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: grasping
  tags: [grasp, parallel-jaw, finger-geometry, tolerance, hand-offset, upright, yam]
  hub:
    stage: plan
    embodiments: [yam_captured]
    arms: 1
    tasks: [pick-place, grasp]
    version: 0.1.0
    provenance:
      authors: [runtime-si]
gap:
  requires: {connector: [robot.grasp_frame, robot.check_motion_path]}
  allowed_tools:
    - robot.grasp_frame
    - robot.check_motion_path
  required_inputs:
    grasp_point: Vec3
    close_heading_deg: float
    top_z: float
  # Optional inputs: tilt_deg, support_z, object_position, hand_offset, width_m, seat_m, spare_m, lowest_m.
  produces_outputs:
    grasp_point: Vec3
    seat_m: float
    toward_wrist_m: float
    toward_tips_m: float
    contact_m: float
    given_json: string
    reason: string
  exit_conditions:
    seated: grasp_point is the tool point that puts the object on the middle of the pads, and the arm reported a path to it.
    as_given: grasp_point is the one that came in. A seat would not let the hand stand off further, the object is wider than a pad, or the arm reported no path.
  canonical_scripts:
    - seat_along_pads: scripts/seat_along_pads.py
  examples:
    - title: Seat a chosen pinch before grasping
      path: examples/canonical_subgraph.json
---

# Seat an upright object along the pads

A pinch is usually aimed with the tool point on the object, and the tool
point of a parallel jaw is the end of its fingertips. The pads go on behind
it for several centimetres. With the hand straight down that costs little:
the object is held by the tips. With the hand leaning, as it must at the edge
of its reach, the pads run back over the object on one side only. The pinch
then holds if the hand stands off toward its tips, and shuts on nothing if it
stands off toward its wrist.

This skill takes the pinch as chosen and returns the tool point that puts the
object's axis on the middle of the pad: further along the way the fingers
point, and lower. It calls `robot.grasp_frame` for the hand's lean and
`robot.check_motion_path` for the new point, and moves nothing.

## What it returns

- `grasp_point`: the tool point to send the hand to, in place of the one that
  came in. The closing heading and the lean stay as they were.
- `seat_m`: how far behind the tool point the object's axis crosses the
  middle of the finger. 0 when the point is as given.
- `toward_wrist_m`, `toward_tips_m`: how far the hand may stand off along its
  lean, each way, and still hold, by the rule below. `given_json` has the
  same two numbers and `contact_m` for the point that came in.
- `contact_m`: how much of the object's length lies on the pads.

A graph can compare `toward_wrist_m` with what the station knows of the
hand's offset, and pick another grasp when it is less.

## How the seat is chosen

The object is taken as an upright shaft from `support_z` to `top_z` on the
axis through `object_position`. The finger is a row of pads, each with a
width, from the captured YAM hand: 14 mm of narrow tip, then 48 mm of
pad 38 mm wide, then the root. The shaft is held when at least 8 mm of it
lies more than 2 mm inside a pad. That rule was fitted to three scans of the
hand's offset in the captured twin and is within one 5 mm step of each.

The seat puts the shaft's axis `seat_m` (39 mm, the middle of the wide pad)
behind the tool point and its top 5 mm before the end of the wide pad. A tool
point that would come nearer than `lowest_m` to the support is raised. The
seated point is taken when the hand may then stand off further on its worse
side, or as far with 10 mm more of the shaft on the pads. When the arm has no
path to it, or to a point `spare_m` further from its shoulder, two thirds and
one third of the seat are tried.

## Wiring

Between the grasp choice and the grasp:

```json
{
  "seat": {
    "grasp_point": {"$ref": "choose.grasp_point"},
    "close_heading_deg": {"$ref": "choose.close_heading_deg"},
    "tilt_deg": {"$ref": "choose.tilt_deg"},
    "width_m": {"$ref": "choose.width_m"},
    "top_z": {"$ref": "find_target.top_z"},
    "support_z": {"$ref": "find_target.support_z"},
    "object_position": {"$ref": "check.object_position"},
    "hand_offset": {"$ref": "remember.hand_offset"}
  }
}
```

Both exits lead on to the grasp, which takes `grasp_point` from this skill.
The attempt history keeps the point the choice made, so that a pinch that
failed is recognised when it is offered again.

A grasp held this way hangs lower from the tool point than one held by the
tips, and sits behind it. A place step that lets go at a height and a spot
given for the tool point lets the object go higher and further back by the
seat. `grasping-with-yam` reports both as `hang_m` and `object_offset`.

## What was measured

All of this is simulation, in the captured twin of a real YAM station on 2026-12-23, with
15 N a finger, MuJoCo's default contact and a marker 16 mm thick and 120 mm
tall standing 0.61 m from the arm's shoulder, where the hand leans 34
degrees. Nothing here has run on the robot.

The seat written by hand into the controller that ran on the station:

| | tool point on the marker | seated |
| --- | --- | --- |
| hand may stand off toward the wrist | 0 mm | 25 mm |
| hand may stand off toward the tips | 30 mm | 40 mm, 2 of 14 steps lost in the lift |
| arm as the station's arrives, 8 trials | 8 picked, all 8 slipped in the carry | 7 carried and placed |
| and the hand 8 mm toward the wrist | 0 of 8 | 8 of 8 |
| and 10 mm higher as well | 0 of 8 | 8 of 8 |

This skill between `choose` and `grasp` of `pick-place-with-visual-regrasp`,
16 starts each, trials that ended with the marker placed and reported so:

| | recipe as it stands | with the seat |
| --- | --- | --- |
| marker at that place, arm as the station's arrives | 15 | 16 |
| and the hand 8 mm toward the wrist | 12 | 16 |
| and 10 mm higher as well | 12 | 16 |
| random layouts, arm as the station's arrives | 16 | 15 |
| and the hand 8 mm toward the wrist | 16 | 16 |

Starts not used for any choice above, pen `holdout/80..99`, opened once on
2026-12-23, done of 20 (simulation):

| condition | without | with this skill |
| --- | --- | --- |
| random layouts, arm as the station's arrives | 17 | 17 |
| and the hand 8 mm toward the wrist | 19 | 20 |
| marker at its place on the real station, hand 8 mm toward the wrist | 13 | 20 |

The three lost in the first row are the same three starts in both graphs.

On an apple, a banana and a ring (`train/0..15`, the first two conditions, simulation,
2026-12-23) it returned `as_given` every time and the results were the same as without it: 16 and 16
of 16, 1 and 3, 16 and 16.

On the real station the camera read the hand 7 to 10 mm toward the wrist at
that place (2026-12-19, hardware), and five runs there shut the jaws on
nothing three times each.

## What it cannot tell

- The rule is for a round shaft about 16 mm thick. An object wider than a pad
  (38 mm) is returned as given.
- Toward the tips the rule said 33 mm and the scan held to 40 mm. Beyond the
  root of the finger the hand's body meets the object's top.
- The seated point is further from the arm's shoulder and lower. In the twin
  a straight rise from it left the arm's reach when the hand stood 10 mm
  further out than reported. Withdrawing along the finger, up and toward the
  shoulder, did not.
- Along the closing axis nothing changes: open jaws forgive that offset.
