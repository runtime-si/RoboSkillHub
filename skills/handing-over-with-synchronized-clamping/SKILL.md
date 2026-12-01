---
name: handing-over-with-synchronized-clamping
description: Hands a held object from one arm to the other with both hands
  closed on it at once - the receiver opens, comes in along its approach to
  the given grasp pose and closes while the giver still holds; only when the
  receiver's jaws read a hold does the giver open and back out, and the
  receiver's hold is checked again after that. Before anything moves both
  arms' IK is checked at the handover point (moved along the line between
  the hands when it fails), and the receiver closes only where its arm is
  predicted and read at least 10 mm (+5 mm for the capsule model's error)
  clear of the giver's (else it backs off and comes in along another
  approach); given the object's box, the giver first turns its jaws to face
  the receiver and the receiver's grasp is planned on the far end. Use for an in-air handover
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
    version: 0.4.0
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
    - robot.go_to_pose_cartesian
    - robot.solve_ik
    - robot.get_observation
    - robot.describe_arm
    - robot.forward_kinematics
  required_inputs:
    receiver_pose: Se3Pose
  produces_outputs:
    receiver_grip: float
    giver_grip: float
    handover_shift_m: float
    approach_yaw_deg: float
    min_clearance_m: float
  exit_conditions:
    handed_over: The receiver closed on the object (jaws over 0.05), the giver then opened and backed out 6 cm, and the receiver still holds.
    receiver_missed: The receiver's jaws closed to empty; it opened and backed out, and the giver never opened (it still holds the object).
    dropped: The giver held nothing to begin with, or the receiver's jaws read empty after the giver let go.
    unreachable: No IK for the giver's hold and the receiver's pre-grasp and grasp at the handover point or at any of its moves along the line between the hands (nothing moved), or the receiver's approach moves were refused; nothing was released.
    no_clearance: Every receiver approach tried was predicted, or read at the grasp, under margin (10 mm) from the giver's arm; the receiver backed off open and the giver still holds.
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

Before that (added after the twin run of 0.1.0, which closed twice with the
arms 0.1 / 0.3 mm apart and missed the pre-grasp at two points):

1. **Reachability.** `robot.solve_ik` for the giver's hold and the receiver's
   pre-grasp and grasp; if one fails, the handover point is moved along the
   horizontal line from the giver's to the receiver's tool centre
   (`SHIFTS = 0, ±3, ±6, ±9, ±12 cm`) and the giver carries the object there.
2. **Clearance margin** (`MARGIN = 10 mm`, checking-dual-arm-clearance's
   capsules): predicted for the receiver's pre-grasp -> grasp legs against the
   giver standing, and read again at the grasp before the receiver closes,
   each over the receiver's jaws sweeping from open to the expected closed
   opening (`SWEEP = 3` openings down to `closed_grip`, default the giver's
   own opening on the same object): closing is what brings its fingertips to
   the giver's. If either is under the margin the receiver backs off open and
   comes in along its approach turned about the vertical
   (`YAWS_DEG = 0, ±25, ±45`, the whole grasp pose turned about the grasp
   point), at most `MAX_APPROACHES = 3`. When the straight line from where
   the receiver stands to its pre-grasp has no IK, that leg is predicted as
   a joint move instead.
3. **Receiver grasp planning** (0.3.0, when `object_obb` - the held object's
   box where it is now - is given; `receiver_pose` is then not used). The
   handover axis is the box axis nearest the giver's approach; the receiver's
   tool centre goes on the far part of it (`FAR_BAND = 10-50 %` of the length
   past the centre, depths `FAR_STEPS = 30, 35, 40, 45, 50 %` tried in turn;
   the giver holds the near part), closing across one of the two other axes
   (at most `MAX_WIDTH = 90 mm`) and approaching square to the handover axis
   or tilted towards the far end (`TILTS_DEG = 0, 30, 60, 90`): the least tilt
   first and, at one tilt, the closing axis square to the giver's jaws first.
   A grasp is rejected when its closed fingertips (`FINGERTIP` boxes, 42 x 24
   x 8 mm, grown by `BOX_GAP = 1 mm`) intersect the giver's, when its wrist
   would come from beyond the object, or when the pre-grasp and grasp have no
   IK; none left is `no_clearance` with nothing moved.
4. **Presentation and model gap** (0.4.0). With `object_obb` (and
   `present=True`, the default) the giver first turns the object about the
   vertical through its centre so its jaws' closing axis points at the
   receiver's tool centre (`presentation_yaw`, the full turn then half of it,
   `PRESENT_FRACTIONS`; a refused turn goes back): the receiver then comes in
   from its own side, closing square to the giver's jaws. Every capsule
   reading (predicted and at the grasp) must keep `margin + MODEL_GAP`
   (`MODEL_GAP = 5 mm`): the capsules read 9-13 mm where the meshes were
   4.8-6.3 mm apart, and once 10.4 mm where they were 1.1 mm apart.

## Checks

FakeContext unit tests (`tests/bundles/test_handing_over_with_synchronized_clamping.py`)
with a fake two-arm robot: the giver opens only after the receiver closed;
a receiver miss leaves the giver holding; a slip after release is
`dropped`; an empty giver; a refused receiver move; bad arms; the point
moved along the line; the measured margin backing off to another approach;
the closing sweep checked down to the giver's opening; the far-band grasp
planner; the giver's presentation turn.

YAM station twin (cross-arm collisions on, left gives, right receives with
handing-over-between-arms' grasp, 4 handover points x {30 mm cube, 20x20x70 mm
peg}, mesh gap polled every 20 ms):

| version | handed_over | no_clearance | unreachable | drops | least polled arm gap |
|---|---|---|---|---|---|
| 0.1.0 | 4/8 | - | 4/8 | 0 | 0.1 / 0.3 mm (two runs) |
| 0.2.0, margin with open jaws | 4/8 | 1/8 | 3/8 | 0 | 0.2 / 0.3 mm: closing took 18 / 15 mm at the grasp to 2.5 / 0.5 mm |
| 0.2.0, closing sweep | 2/8 (peg) | 3/8 (cube) | 3/8 | 0 | 10.0 mm |
| 0.3.0, receiver grasp planned on the far band | 2/8 (peg 0, 1) | 6/8 (nothing moved) | 0/8 | 0 | 4.8 mm (peg 1; peg 0 6.3 mm) |
| 0.4.0, giver turn + 5 mm model gap, high pick, point 4 cm towards the receiver | 0/8 | 8/8 | 0/8 | 0 | - (nothing closed) |
| same, no giver turn | 0/8 | 8/8 | 0/8 | 0 | - (link 4 into the giver's arm at 7/8 points, 4/8 with the turn) |
| same, model gap 0 (10 mm only) | 2/8 (peg 0, 1) | 6/8 | 0/8 | 0 | 1.1 mm (peg 1, 11 polls under 2 mm; peg 0 18.3 mm) |

With the sweep no run comes under 10 mm, but every cube run stops at
`no_clearance`: closed on the 30 mm cube 25 mm under the giver's tool centre,
the receiver's tips are predicted 6-16 mm into the giver's at every approach
yaw. That grasp has to move further from the giver's (a lower grasp, from the
planner) for a short object. Two points stay `unreachable` for both objects
even with the point moved ±12 cm.

0.3.0 plans that grasp itself. The 30 mm cube is still not handed over: the
giver holds it 11 mm above its centre, so its fingertips reach down to the
centre; every receiver grasp at 30-50 % below the centre has its closed
fingertips overlapping the giver's (both closing axes, the giver's tool centre
is 2-3 mm off the cube's), and the only one that clears (perpendicular, tool
centre at the bottom face) has no IK. The peg's two far points get a
perpendicular tilt-0 grasp too, but the receiver's arm is predicted to pass
through the giver's gripper on the way to the pre-grasp (link 4, 48-57 mm
deep), so nothing moves. The capsule prediction reads 9-13 mm where the
mesh gap polled at the grasp is 4.8-6.3 mm: the 10 mm margin is not 10 mm of
real clearance.

0.4.0 tried the fixes for those causes on the same 8 cases (harness: the
giver picks the cube with its tool centre at the top face, fingertips on the
top 40 %; the peg 22 mm above its centre; handover points moved 0 / 4 / 8 cm
towards the receiver). None reaches 6/8. With the 5 mm model gap nothing
closes (0/8 at 0, 4 and 8 cm); a single 4 cm run got peg 0 handed over with a
21 mm measured gap. Without it the turn gives 2/8 again, and peg 1 closed
with the meshes 1.1 mm apart under a 10.4 mm capsule reading. What stops the
rest: on the far points (2, 3) the receiver's link 4 is predicted 20-60 mm
into the giver's link 4 / gripper on its joint move to the pre-grasp, at
every approach yaw; on the cube its gripper or tips reach the giver's
fingertips (-36 to +5 mm). Tipping the object's held axis towards the
receiver (90, 60, 45, 30 deg) was tried and removed: no IK at 60-30, and the
servo refused 90 after a few degrees, three times dropping the object.

## Limits

- The hold is read from the jaw opening only (no force); a grip on the very
  edge of the object passes.
- Without `object_obb` the receiver's grasp pose comes from the caller
  (handing-over-between-arms plans one).
- A short object held near its middle (the 30 mm cube) leaves no far band
  for the receiver's fingertips: give it higher in the giver's hand first
  (even at the top face the 30 mm cube was not handed over in the twin).
- The receiver's joint move to the pre-grasp is only checked, not planned:
  where it sweeps through the giver's arm the handover stops at
  `no_clearance`; a route around the giver is left to the caller.

## Provenance

The phase order of dual-arm-dlo-collision-avoidance
(`simulation/demo_pick_cube.py`, MIT); no code used.
