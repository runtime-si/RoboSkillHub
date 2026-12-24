---
name: ranking-yam-grasps-from-points
description: Choose where, how low and at which heading a YAM arm should pinch a tabletop object from measured surface points alone, ordered by what the finger's shape can hold and by what already failed in this run. Use after locating the object and its neighbours, before the pick, and again after an empty grasp or a slip.
license: Apache-2.0
compatibility: requires gap>=0.1, numpy
metadata:
  category: grasping
  tags: [yam, grasp, ranking, regrasp, point-cloud, parallel-jaw]
  hub:
    stage: plan
    embodiments: [yam_captured]
    arms: 1
    version: 0.2.0
    tasks: [pick-place, grasp]
    provenance:
      authors: [runtime-si]
gap:
  requires: {connector: [robot.grasp_frame, robot.check_motion_path]}
  allowed_tools:
    - robot.grasp_frame
    - robot.check_motion_path
  required_inputs:
    points_json: string
    target_obb: OrientedBoundingBox
    hover_z: float
    lift_z: float
  produces_outputs:
    grasp_point: Vec3
    close_heading_deg: float
    tilt_deg: float
    preshape: float
    carry_tilt_deg: float
    cradle_deg: float
    hover_pose: Se3Pose
    centre_pose: Se3Pose
    centre_opening: float
    lift_pose: Se3Pose
    carry_pose: Se3Pose
    release_pose: Se3Pose
    score: float
    width_m: float
    failed_leg: string
    candidates_json: string
    reason: string
  exit_conditions:
    selected: The best grasp the arm reported a path for.
    none_reachable: No pinch fits the object, or the arm reported no path for those that do.
    exhausted: Every distinct pinch that fits already failed in this run.
  canonical_scripts:
    - yam_rank: scripts/yam_rank.py
  examples:
    - title: Rank from points and take the best reachable grasp
      path: examples/canonical_subgraph.json
---

# Rank YAM grasps from surface points

The script turns the points seen on an object into pinches, scores each one,
and asks the arm for a path in that order. The first grasp with a path for the
pick, the lift, the carry and the release is returned. It uses no object
model and no simulator state.

## Inputs

- `points_json`: world points on the object, `[[x, y, z], ...]` in metres, as
  `locating-tabletop-targets` returns them. Only the seen upper side is needed.
- `target_obb`: its upright box.
- `obstacles_json`: points on what stands around it.
- `support_z`: height of the surface under it. Without it the box's underside
  is taken.
- `hover_z`, `lift_z`: tool heights above the pick, for a hand kept vertical.
- `carry_point`: where the object's middle goes, with `z` the tool height of
  the crossing. Leave it out for a pick alone.
- `history_json`: earlier attempts as rows of `grasp_point`,
  `close_heading_deg` and `outcome`, with the measured `hand_point` if known.
- `prior_json`: `{"grasps": [...]}` from offline trials. Without one the
  geometry decides alone.
- `cradle_deg` (0): how far to pitch the hand while it lifts.
- `hand_off_m` (0.010): how far the hand may stand nearer to the arm's base than
  the arm reports. Pass 0 when that offset is measured and corrected elsewhere.
- `max_queries` (40): path questions to the arm at most. Something tall gets up
  to a third more, for the higher pinches below.
- `rim_pinches` (false): also offer pinches across the wall of a hollow
  object, one finger inside it. See "Rim pinches" below.

## What makes a pinch good

The score is a product, and `candidates_json` lists its factors.

- `hold`: the finger has a shoulder 15.5 mm above the tool centre and is
  recessed above it. A round object whose widest level sits in that recess is
  locked. One held on the tip pad slides down and off within seconds. So the
  tool goes 28 to 45 mm below the widest level, and for a flat object as low
  as the support allows. Objects with upright sides are pinched near the middle.
  If the arm can reach none of those pinches, the script tries again higher on
  what is tall for its width, up to 30 mm under its top. That finds room above
  the rim of a bowl next to a pen. Closer to the top a pen turns in the hand.
- `fit`: the room left on both sides of the object when the open jaws come down.
- `catch`: how much of the pads' window along their width is left. A round
  outline is held only near the middle of the pads. A ring 5 mm off that middle
  is pressed out while the jaws close, and an apple more than about 11 mm off
  the middle of the wide recessed part rolls out in the carry.
- `balance`, `square`, `pads`, `whole`: distance to the middle, faces square to
  the closing axis, overlap of the pads, and whether the whole section was seen.

`fit` and `catch` are averages over a hand that stands 0 to `hand_off_m` nearer
to the arm's base than it reports, which is the side the real station's hand is off to.
Open jaws take up such an offset along the closing axis and the pads do not
across it. So narrow objects are closed on along the way to the base. Where the
offset still falls across the pads and the window is narrow, the aim moves
outward by up to half of it.

An object that is not clearly long is pinched through its middle, taken from
the extents of its outline.

`preshape` is fully open unless a neighbour stands where a finger comes down.
Close in one go (`close_steps` 1 in `grasping-with-yam`), so that the full
force stays on when the object settles.

## Rim pinches

A bowl wider than the open hand has no pinch through its middle, and a cup
pinched through its middle is squeezed across its empty inside. With
`rim_pinches` the script also offers the wall. The geometry is that of
`grasping-container-rims` (RoboRSI's `grasp_rim`), worked out from the points
and asked of the arm through the same pose, path and gripper calls as every
other pinch here.

- An object counts as hollow when its middle, seen from above, lies 18 mm or
  more under its top or shows nothing. That is the room a fingertip needs
  under the rim.
- Every closing line through the middle crosses the rim twice. Both crossings
  are candidates, every 10 degrees round, so the arm's reach and the
  neighbours decide which side is taken.
- The tool goes 12 mm under the rim. The wall's width is what is seen of it
  from above within 14 mm of the top, plus the gap a flat pad leaves against
  the inside of a round wall. A wall more than 20 mm across is not a rim.
- The jaws open as far as the room inside allows: fully, or 30 or 18 mm more
  than the wall. A neighbour where the outer finger comes down rules that
  crossing out.
- The factors are `fit`, `catch` (how far the wall runs on between the open
  jaws before it bends away), `pads`, and `hangs`, which falls with the
  distance from the object's middle, since what is held by one wall hangs to
  one side.

Rim candidates carry `"kind": "rim"` in `candidates_json`. The hand stays
upright for them: no pitched lift and no centring squeeze.

Not covered: a plate, whose rim is too shallow for a finger inside, a handle,
and a wall that leans outward more than the pads' recess. `RIM_WALL_M` and
the `hangs` factor are guesses. On 2026-12-23 the rim pinches were checked on
synthetic bowls, cups, tubes and plates only (`tests/test_yam_rank_rims.py`):
no twin scene and no robot has picked a container by its wall with them. With
`rim_pinches` off the script answered the same as before the change on 304
synthetic cases.

## After a failed attempt

A slip lowers the score of the same pinch and of higher ones at that place. A
close on nothing says that the hand is off or too high. It counts against
everything near it within about 35 degrees, so the next pinch is turned, where
the open jaws forgive the offset that the pads missed by. If only similar
pinches remain, the point moves over by 9 mm, along the pads both ways, then
along the closing axis.

## Outputs

`grasp_point`, `close_heading_deg`, `tilt_deg` and `preshape` go to
`grasping-with-yam`, together with `hover_pose` and `lift_pose`. `carry_pose`
and `release_pose` go to `placing-with-yam`. They put the object's middle over
`carry_point`. `width_m` is the measured width between the fingers and `score`
the estimated share of such grasps that hold.

`hover_pose` is above the pinch. For a pinch under 20 mm over the support its
fingertips are tipped 10 degrees towards the arm's base. Each joint of the arm
stops a little short along its own direction of travel, and straightening the
wrist on the way down makes those errors cancel in height. In the twin the tool
then ended a median 0.8 mm above the 4 mm it was sent to, against 12.7 mm from
an upright hover pose.

The hand stays upright where the arm allows it. When a leg is refused, that leg
gets its own remedy before another heading is asked for: the hover is tipped
another way, and the pick, lift or carry leans outward by 15 degrees more.

A path counts as refused, too, when the arm does not reach the same poses 8 mm
further out. The station accepts a pose that the arm meets within 7 mm and does
not say how far off it stays, so at the edge of its reach the hand stops short
of the object. Leaning more takes it back inside. Only if no pinch has that much
room to spare is the best one at the edge returned.

`carry_tilt_deg` is that lean at the goal and `cradle_deg` the pitch after the
lift. With `none_reachable`, `failed_leg` names the furthest leg that any grasp
got to: `hover`, `pick`, `lift`, `carry` or `release`.

`centre_pose` is empty for most objects. For one that the pads would press out
it is the same pinch a quarter turn off, and `hover_pose` belongs to it. Closing
there to the fraction `centre_opening` and opening again brings the object to
the middle of the hand. The pinch then starts from where the hand stands.

## Where the numbers come from

The finger's profile is that of the captured YAM hand. How well a level
holds was measured on 181 apple and banana holds in its MuJoCo twin,
at 15 N per finger. They describe the twin. The real hand has not been tested
with this skill.
