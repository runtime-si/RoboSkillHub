---
name: pushing-to-a-target-region-with-residual-physics
description: Push a loose block lying on the table into a target region with a closed hand, one push at a time - predict each candidate push (face, contact offset, travel) with ActivePusher's analytic quasi-static push model plus a residual fitted to the pushes this object has already received, take the push that lands nearest the region centre, observe the object, refit, repeat. Use to slide flat parts (dominoes, plates) into place instead of carrying them, or when a grasp is not available.
license: MIT
compatibility: requires gap>=0.1
metadata:
  category: manipulation
  tags: [push, nonprehensile, region, residual-model, closed-loop, pick-place]
  hub:
    stage: plan
    embodiments: [any]
    tasks: [pick-place]
    version: 0.1.0
    provenance:
      code: https://github.com/elpis-lab/ActivePusher/blob/2ea717b2d10e/models/physics.py
      upstream_license: MIT
gap:
  allowed_tools:
    - robot.get_ee_pose
    - robot.go_to_pose
    - robot.go_to_pose_cartesian
    - robot.close_gripper
    - robot.grasp_frame
  required_inputs:
    region_center: Vec3
    region_half_extents: Vec3
    object_half_extents: Vec3
  produces_outputs:
    pushes: int
    final_xy_yaw: Any
    error_m: float
    history: Any
    detail: string
  exit_conditions:
    in_region: The observed object centre lies within the region's half extents of its centre (possibly after 0 pushes).
    max_pushes: max_pushes pushes made and the centre is still outside the region.
    lost_object: The locate tool did not see the object, or it jumped more than 25 cm or fell 5 cm between two looks.
    unreachable: The hover or the descent behind the object was refused or ended more than 12 mm off; that push was not made.
  canonical_scripts:
    - push_to_region: scripts/push_to_region.py
  streaming: false
---

# pushing-to-a-target-region-with-residual-physics

Closed-loop pushing of a block into an axis-aligned region on the table, ported from
[ActivePusher](https://github.com/elpis-lab/ActivePusher) (MIT, Elpis Lab).

## How it works

1. Look at the object with `locate_tool` (an OBB: centre and orientation; any perception tool, or
   `sim.get_object_obb` in the twin). In the region already: `in_region`, no push.
2. Score every candidate push: face (4 quarter turns), contact offset along the face (-0.6..0.6 of its half
   length), travel past contact (2-12 cm). The predicted motion is ActivePusher's `push_physics`
   (quasi-static sticking contact, limit-surface constant c = 18.7 mm, sine velocity profile, contact breaks when
   a corner passes the pusher) **plus a residual**. The push whose predicted centre ends nearest the region
   centre wins.
3. Push with the closed fingers across the push direction: hover behind the face, descend to half the object's
   height (never under 15 mm tool-centre height), travel, rise.
4. Look again; the difference between the observed and the analytic motion, in the push frame, is one more
   residual sample. Refit and go to 2.

The residual is a ridge regression on (travel, travel x offset, 1) per output (dx, dy, dyaw), fitted to the
`history` passed in plus the pushes of this call; the call returns the extended `history`, so a graph can carry
what it learned about an object (friction, slip, the pusher's real contact point) to the next call.

## What changed from ActivePusher

- ActivePusher trains a neural residual offline on hundreds of pushes chosen by active learning (BAIT), then
  plans whole push sequences with OMPL control planning. Here the residual is a small linear model fitted
  online from the pushes already made, and the plan is one push at a time, re-planned on the observed pose
  (closed loop). The active-learning data collection and the OMPL planner are not ported.
- A centred push (zero offset) no longer breaks contact on its first step (in the upstream batch code
  `sign(0) = 0` marks it broken at once).
- Moves go through the connector's `robot.*` tools; refusals and servo timeouts are judged by reading the hand
  back (12 mm), as in dropping-into-a-bin-from-above.

## Inputs

| input | meaning |
| --- | --- |
| `region_center`, `region_half_extents` | Target region on the table, world frame [m] (x, y used). |
| `object_half_extents` | The block's half sizes in its own frame (x, y along its faces, z up). |
| `locate_tool`, `locate_args` | Tool returning `{"obb": {"center", "orientation"}}` for the object. |
| `max_pushes` (6), `max_distance` (0.12 m) | Budget and longest single push. |
| `use_residual` (true), `history` ([]) | Residual on or off (physics only); earlier pushes to learn from. |

## Twin numbers

See the PR for the latest run (YAM station twin, cube / domino block / 50x30x20 mm block, three 10 cm targets,
residual on vs physics only).
