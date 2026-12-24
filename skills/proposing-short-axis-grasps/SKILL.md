---
name: proposing-short-axis-grasps
description: Propose top-down grasps whose jaws close ACROSS an elongated
  object's short axis, derived from its oriented box. Use when the object is
  longer than it is wide, as the first grasp-proposal rung — a handle, a
  spanner, a screwdriver, a bar, a laid-down bottle — where closing along the
  length would put the fingers down the object and meet them on each other.
  Declines when the short axis is wider than the hand opens, which is the
  signal to try `proposing-side-grasps` rather than to re-tune this one.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: grasping
  tags: [grasping, propose, geometric, cpu, pick, place]
  hub:
    stage: propose
    embodiments: [any]
    tasks: [pick-place]
    version: 1.0.0
    provenance:
      code: https://github.com/graph-robots/open-robot-skills/tree/752dfbd96968d4d08379f8111765efbf6457800b/skills/proposing-short-axis-grasps
      upstream_license: Apache-2.0
gap:
  allowed_tools: []
  produces_outputs:
    positions_json: string
    close_heading_deg: float
    grip_width_m: float
    reason: string
  exit_conditions:
    proposed: A closing heading and one or more stations along the long axis.
    declined: The short axis exceeds the jaw span. Route to another propose rung.
  required_inputs:
    target_obb: OrientedBoundingBox
  canonical_scripts:
    - propose_short_axis: scripts/propose_short_axis.py
  streaming: false
---

# proposing-short-axis-grasps

One strategy for the **propose** stage of a pick: a top-down grasp across the
narrow dimension of an elongated body. The closing direction is perpendicular
to the long axis. A simulator's `grasp_yaw` along that long axis would put
the fingers in the wrong orientation.

## Why this is its own skill

A pick has stages — propose, select, approach, close — and each has more than
one strategy. Treating "grasping" as one indivisible thing is what leaves a
policy with a single approach and nowhere to go when it does not fit: it can
only jitter the numbers of a strategy that structurally cannot work. Proposing
is separated from selecting so that a refusal here (*"the short axis is wider
than the hand"*) is a **routable exit** to a different rung, not a failed
episode.

## When to use

- The target is longer than it is wide: a handle, spanner, screwdriver, bar.
- Top-down access is available.
- Any privilege tier. The box may come from `sim.get_object_obb` **or** from
  `geometry.compute_obb` over a segmented cloud — this skill cannot tell which,
  which is what makes it portable to the vision body.

## When NOT to use

- The top is blocked (a shelf, a lid) — use `proposing-side-grasps`.
- The body is roughly cubic; there is no meaningful short axis to close across.
- The graspable part is a concave interior (the inside of a ring, a pivot
  between two plates). A box has no opinion about concavity, and neither has
  this skill.

## Captured YAM pick and place

Supply an oriented box in world coordinates from the task or perception.
`center` and `extent` are xyz dictionaries in metres, with **half** lengths
in `extent`. `orientation` is a wxyz quaternion. No robot call is needed to
compute these candidates. The `positions` list is also available as JSON for typed graph ports.
Pass `positions_json` and `close_heading_deg` to
`selecting-a-yam-grasp`, then the selected point and heading to
`grasping-with-yam`. A measured jaw opening alone cannot identify the object.

## Example with simulator or point-cloud tools

```text
describe → get_obb → propose → frame → select → END
```

1. **`describe`** — `tool: robot.describe_gripper` (for the jaw span).
2. **`get_obb`** — `tool: sim.get_object_obb`, `inputs: {object_name: …}`.
   At `camera_only`/`none`, substitute `geometry.filter_and_compute_obb`.
3. **`propose`** — `script: scripts/<sg>/propose_short_axis.py`, inputs
   `target_obb = Ref("get_obb.obb")`, `gripper = Ref("describe")`.
   Router on `route`: `proposed` → `frame`, `declined` → the subgraph's
   `declined` exit.
4. **`frame`** — `tool: robot.grasp_frame`, `inputs:
   {close_heading_deg: Ref("propose.close_heading_deg")}`.
5. **`select`** — hand `propose.positions` and `frame.rotation` to
   `selecting-reachable-grasp`, which walks them.

## Required end states

| End state | Meaning |
|---|---|
| `proposed` | A heading and stations. Continue to select. |
| `declined` | The hand cannot span this object's short axis. Route to another propose rung — do not retry this one with different numbers. |
