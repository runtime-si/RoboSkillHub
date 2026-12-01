---
name: inserting-a-cable-plug-by-perception-gated-descent
description: Inserts a held plug, peg or pen top-down into a hole whose pose
  comes from the wrist camera's RGB-D - looks from a standoff over the prior
  and locks the target once three hole estimates (depth hole map, ring on the
  face and disc open; round or square) agree within 1.5 mm, then descends
  along the hole's axis in 10 mm steps only while the perception gate holds
  (the hole re-observed within 2 mm of the lock and the tip within 2 mm of
  it), re-looks and re-locks when it does not, finishes under the blind
  height with a stop-on-contact push and routes a stop above the seat as
  blocked_above_seat. Use when one arm holds the object tip-down (`held`, a
  tip offset measured by measuring-a-held-tip-offset-by-contact-descent) and
  the hole is known only roughly (`hole`, a few mm to ~1 cm off), e.g. a
  pen into a holder hole located by locating-a-hole-lattice-by-wide-search or
  a plug into a port, on an arm with no force sensor.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: manipulation
  tags: [insertion, peg-in-hole, cable, plug, perception, top-down, contact]
  hub:
    stage: execute
    embodiments: [any]
    version: 0.1.0
    tuned_on: [yam_i2rt]
    tasks: [insertion, cable-routing]
    provenance:
      authors: [skr3178, runtime-si]
      code: https://github.com/skr3178/aic/blob/0ac5c5d2b16f/aic_example_policies/aic_example_policies/ros/PerceptionInsertSFPDrive.py
      upstream_license: Apache-2.0
    notes: Top-down holes only (axis within 30 deg of down); the gate needs a wrist camera with depth.
gap:
  requires: {connector: [robot.move_cartesian_until_contact]}
  allowed_tools:
    - robot.get_ee_pose
    - robot.get_observation
    - robot.go_to_pose
    - robot.go_to_pose_cartesian
    - robot.move_cartesian_until_contact
    - robot.solve_ik
    - robot.open_gripper
  # Inputs (dicts or their JSON text): held and peg as inserting-a-held-peg-top-down's;
  # hole {T_world_mouth: Se3Pose (z down into the hole), diameter_m (side for a square),
  # depth_m, shape?: round | square}.
  produces_outputs:
    stage: string
    locked: Vec3
    prior_error: float
    views: int
    realigns: int
    gate_fails: int
    contact_depth: float
    shortfall: float
    released: bool
    elapsed_s: float
  exit_conditions:
    inserted: The tip went at least 4 mm past the locked mouth along the axis (hand read back); the object was released and the hand backed out.
    blocked_above_seat: Every gated descent ended with the tip stopped at or above the mouth (shortfall says by how much); the source's "plug stops above the datum" - a mechanical block, not perception.
    target_lost: No three agreeing hole estimates within search_radius of the prior, or the gate kept failing (hole not re-observed, or re-observed off the lock) through max_realign re-alignments.
    unreachable: A move was refused, the hand could not be read, or the axis is not top-down.
---

# Inserting a cable plug by perception-gated descent

Ported from the AI-for-Industry Challenge entry
[skr3178/aic](https://github.com/skr3178/aic) (Apache-2.0),
`PerceptionInsertSFPDrive` on `PerceptionInsert`: estimate the port from the
camera, **freeze the target once converged** (re-estimating every step made the
arm chase a drifting detection into a jam), approach to a safe height, descend
along the port axis, reject estimates that jump, and read a stop above the seat
as a mechanical block.

What changed for a YAM and for held-object-into-hole in general:

- **Port estimate**: the YOLO / DualPoseNet regressors (own weights) are
  replaced by a depth hole map, `hole_map` of
  `locating-a-hole-lattice-by-wide-search`: per 1 mm cell, face or open; a hole
  is a disc open inside a ring of face. Works for round holes, square pen
  holes (`shape: square`: the ring is put past the corners) and port openings.
- **Gate instead of a blind frozen descent**: the lock stays frozen (no
  chasing), but each 10 mm step re-observes the hole. The step is taken only
  when the re-observation is within `gate_tol` of the lock and the tip (hand
  read back x tip offset) is within `gate_tol` across the axis. Two unseen
  views in a row, or one off the lock, send the hand back to the standoff to
  re-look and re-lock. Under `blind_height` (12 mm) the held object hides the
  hole, and the push of `inserting-a-peg-with-pose-refinement` (stop on contact)
  finishes, as the source's force-stopped descent did.
- **Force stop**: the UR5e wrist F/T becomes the hub's stop-on-contact moves;
  `verifying-grasps`' `verify_reach` measures the `stopped_short` shortfall
  along the axis, reported as `shortfall`.
- **Tip**: from `held` (`tip_offset_m` from
  `measuring-a-held-tip-offset-by-contact-descent`, or a peg length).

## Measured (YAM twin, pens-like clearance)

See the PR: square-hole twin (16.5 mm round peg, 18.2 mm square hole, 0.5 mm
chamfer, 30 mm deep), prior hole pose offset 2-8 mm in a random direction,
against `inserting-a-held-peg-top-down` on the same cases.

## When it is the wrong tool

A hole on a wall (not top-down), no depth camera, or a press fit that needs
force: use `pressing-in-with-guarded-push` after entry.
