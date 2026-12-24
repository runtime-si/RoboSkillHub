---
name: searching-around-an-empty-grasp
description: After a grasp whose jaws shut on nothing while the object stayed where it was, give the hand offset to try next (lower and to each side across the closing axis, in an order the graph chooses), and keep the offset that first touches the object. Use when a pick and place loop grasps again after an empty grasp and the arm may stand somewhere other than it reports, for example a hand that is higher than its encoders say or off to one side of where the camera puts it.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: recovery
  tags: [retry, loop, grasp, calibration, hand-offset, yam]
  hub:
    stage: recover
    embodiments: [any]
    tasks: [pick-place, grasp]
    version: 0.1.0
    provenance:
      authors: [runtime-si]
gap:
  allowed_tools: []
  required_inputs:
    history_json: string
  # Optional inputs: hand_offset, object_position, step_m, still_m, probes, order, toward.
  # Bound by name from this skill's own last visit: search_json.
  produces_outputs:
    hand_offset: Vec3
    search_json: string
    probe: int
  exit_conditions:
    probe: The last grasp shut on nothing and the object lies where it lay. hand_offset is the next one to try.
    measured: The last attempt touched or moved the object. The offset it used stays, and a search that was running ends on it.
    unchanged: There is nothing new to judge. No grasp was made since the last visit, or its record cannot say whether it touched the object.
    exhausted: Every probe was tried and none touched the object. hand_offset is the one from before the search.
  canonical_scripts:
    - search_offset: scripts/search_offset.py
  examples:
    - title: Judge the last attempt of a loop
      path: examples/canonical_subgraph.json
---

# Search around an empty grasp

A grasp can end with the jaws at their closed stop for two different reasons.
The jaws knocked the object away before both touched it, and it now lies
somewhere else. Or they shut beside or above it, and it never moved. The
second kind says the hand was not where the graph believed. Trying the same
grasp again, or another grasp computed from the same belief, misses the same
way.

This skill reads the attempt history of `remembering-grasp-attempts` and the
object's position as it is seen now. It calls no tool. When the last attempt
was `empty` and the object lies within `still_m` (6 mm) of where it lay before
that attempt, it returns the next `hand_offset` to try. Any attempt that
touched the object ends the search, and the offset that attempt used is kept
for the rest of the loop.

`hand_offset` means the same as in `grasping-with-yam` and
`placing-with-yam`: where the hand really is, seen from where the arm reports
it. Those skills send the arm to the target less the offset. A probe that
takes the hand to stand 10 mm higher than it reports therefore sends it 10 mm
lower.

## The probes

Each probe moves the offset from where it stood when the search began, in
steps of `step_m` (10 mm). `order` names the sequence:

| probe | `down_first` (default) | `across_first` |
| --- | --- | --- |
| 0 | 1 down | 1 across |
| 1 | 1 across | 1 across the other way |
| 2 | 1 across the other way | 2 across |
| 3 | 2 down | 1 down |
| 4 | 1 down, 1 across | 1 down, 1 across |
| 5 | 1 down, 1 across the other way | 1 down, 1 across the other way |
| 6 | 2 across | 2 across the other way |
| 7 | 2 across the other way | 2 down |

`order` can also be a JSON list of `[steps across, steps down]`, for example
`"[[1, 0], [2, 0], [0, 1]]"`. `probes` (6) is how many are used.

`toward` says which side counts as across: the side the hand is thought to
stand off to, seen from where it reports, as any horizontal vector. A
station's own reading of the hand fits, and so does the way from the object
to the arm's base. Without it, across is a quarter turn left of the closing
heading.

When the station rejects the grasp that used a probe, for a pose under its
floor or out of reach, the next visit moves on to the following probe. Nothing
is tried along the closing axis: jaws that reach an object centre it between
them, and `remembering-grasp-attempts` learns that part from where the object
ends up.

Which order fits depends on what the approach leaves over.

- `down_first`: on a real YAM station a hand sent near the table stood 6 to 8 mm high in
  seven runs of 2026-12-18 and 12-19. In the twin a hand 8 mm to the side of
  where it reports left a ring pick at 7 of 8, and one that is also 10 mm
  higher took it to 0 of 8, five of them with the jaws shut on nothing
  (2026-12-22, simulation, 15 N a finger).
- `across_first`: for an approach that already arrives at the height it
  reports. In the twin an upright marker was held with the hand anywhere from
  0 to 30 mm to one side across the pads and missed from 5 mm to the other
  (2026-12-22, simulation). The station's camera put the hand 7 to 10 mm toward the
  arm's base at that place (2026-12-19, hardware), which `toward` can carry.
  A probe that stops short of the real offset can knock a standing object
  over instead of clearing it: in that twin, 5 to 15 mm off did.

## In a loop

Place it on the edge from `remember` to the grasp choice, and take
`hand_offset` for the grasp and the place from it:

```json
{
  "search": {
    "history_json": {"$ref": "remember.history_json"},
    "hand_offset": {"$ref": "remember.hand_offset"},
    "object_position": {"$ref": "check.object_position"},
    "search_json": null
  }
}
```

The same skill stands once before the loop with `history_json` `"[]"`, as
`remembering-grasp-attempts` does, to give `search_json` its first value. All
four exits lead on to the grasp choice. `search_json` holds how many
attempts were judged, the offset from before the search and the probe in use.
Left unbound, it takes this skill's own last output. `remember` reads the
latest `hand_offset` by name, so its own corrections continue from the offset
a probe found.

## What it cannot tell

- An `empty` attempt without `object_position` before and after is
  `unchanged`: the record does not say whether the object moved.
- An object that a person puts back between two looks counts as one that
  never moved.
- The offset that first touches the object is within one step of the real
  one, not equal to it.
