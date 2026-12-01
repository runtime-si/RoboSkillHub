---
name: dropping-into-a-bin-from-above
description: Put a held object into a bin by dropping it - carry it at cruise height over the opening, lower it until its lowest point is a safety margin above the rim, release, and check with the overhead camera (a locate tool) that it came to rest inside. Falls back to a normal place on the bin floor when the opening leaves too little room around the object. Use when the bin is open-topped and the object tolerates a short fall.
license: MIT
compatibility: requires gap>=0.1
metadata:
  category: manipulation
  tags: [drop, bin, place, receptacle, pick-place]
  hub:
    stage: execute
    embodiments: [any]
    tasks: [pick-place]
    version: 0.1.0
    provenance:
      code: https://github.com/jimmyyhwu/tidybot/blob/c060278de506699b46ff7361357109cf9dcd5654/robot/controller.py
      upstream_license: MIT
gap:
  requires: {connector: [robot.describe_gripper]}
  allowed_tools:
    - robot.get_ee_pose
    - robot.go_to_pose_cartesian
    - robot.open_gripper
    - robot.get_gripper
    - robot.describe_gripper
  required_inputs:
    rim_center: Vec3
    opening_half_extents: Vec3
    object_half_extents: Vec3
    bottom_below_tool_m: float
  produces_outputs:
    mode: string
    release_height_m: float
    detail: string
  exit_conditions:
    landed: The locate tool saw the object within the opening's half extents of its centre and below the rim.
    missed: The object was seen outside the opening or above the rim, or not seen at all.
    released: Released, but no locate_tool was given to check the landing.
    unreachable: A move was refused (lift, carry or descent), or the opening is too small to drop into and no bin_floor_z was given for a place; nothing was released.
    dropped_early: The jaws were on the closed stop before the release.
  canonical_scripts:
    - drop_into_bin: scripts/drop_into_bin.py
  streaming: false
---

# dropping-into-a-bin-from-above

TidyBot's `drop` primitive is its `place` motion with `place_height` 0.3: the arm
goes to a pose over the receptacle at a fixed height and opens. Here the release
height comes from the bin and the object instead of being fixed.

1. Lift to cruise height (`cruise_above_rim_m`, 6 cm) and carry over `rim_center`.
2. **Choose drop or place.** Drop if the opening leaves at least `lateral_margin_m`
   (15 mm) on each side of the object's larger half extent. Otherwise place, which needs
   `bin_floor_z`: the object's lowest point goes 5 mm above the floor.
3. **Release.** For a drop, descend until the object's lowest point is `drop_margin_m`
   (3 cm) above the rim. `bottom_below_tool_m` is the distance from the tool centre down
   to that lowest point. Open the jaws, then rise back to cruise height.
4. **Check.** `locate_tool` gives the object's position. It must be within
   `opening_half_extents` of the centre and below the rim.

`release_height_m` is the fall height above the rim for a drop, or above the floor for a
place.

## Twin check

YAM station twin, left arm, a walled bin 50 mm high with a square opening 1x / 2x / 3x the
object's longer side, 30 cm in front of the pick spot. A 30 mm cube and a 48 x 24 x 8 mm
domino-sized block, each run once with the skill's own choice and once forced to place.

| opening | drop: landed | place: landed | release over rim (drop) | arm steps, drop / place |
|---|---|---|---|---|
| 1x | - (chose place) | 0/2 | - | - |
| 2x | 2/2 | 2/2 | 30 mm | 100 / 124-127 |
| 3x | 2/2 | 2/2 | 30 mm | 100 / 124-130 |

- Every landing rested within 2 mm of the opening centre.
- The drop saves about a fifth of the arm's servo steps over a place, which comes from the
  shorter descent.
- At 1x there is no clearance. The place descent jams on the rim, the move is not reached and
  the skill returns `unreachable` without opening the jaws.
- The first runs used a 12 cm cruise height. The arm then stopped about 1 cm short over the
  bin with a servo `timeout`, so the default is now 6 cm. A move reported as not reached now
  also counts when the tool centre reads back within 12 mm.

## Limits

- The bin is treated as an axis-aligned rectangle in the world frame. A rotated bin
  needs its opening expressed in that frame.
- A tall or bouncy object can tip out after landing. The check reads only where it
  came to rest.
