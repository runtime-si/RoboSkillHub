---
name: remembering-grasp-attempts
description: Keep the history of a pick and place loop between visits (which grasp was tried, how it ended, where the object was) and say whether another attempt is left. Use when a graph goes back to look and grasp again after an empty grasp, a slip or a misplaced object, and the next choice should depend on what already failed.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: recovery
  tags: [retry, loop, state, history, grasp]
  hub:
    stage: recover
    embodiments: [any]
    tasks: [pick-place, grasp]
    version: 0.2.0
    provenance:
      authors: [runtime-si]
gap:
  allowed_tools: []
  required_inputs:
    attempts: int
  # Optional inputs, wired once the loop has run: object_position, choose_exit,
  # grasp_exit, place_exit, grasp_point, hand_point, close_heading_deg, tilt_deg, preshape,
  # opening_m, closed_opening. Bound by name from this skill's own last visit: history_json,
  # tried, seen_at, hand_offset, subject_was. For several objects in one graph: subject,
  # start_offset.
  produces_outputs:
    history_json: string
    tried: int
    seen_at: Vec3
    choose_exit: string
    grasp_exit: string
    place_exit: string
    grasp_point: Vec3
    hand_point: Vec3
    close_heading_deg: float
    tilt_deg: float
    preshape: float
    opening_m: float
    closed_opening: float
    hand_offset: Vec3
    still: int
    was_put: bool
    looks_json: string
    outcome: string
    subject_was: string
  exit_conditions:
    again: Another attempt is left.
    spent: All attempts were used.
  canonical_scripts:
    - remember_attempts: scripts/remember_attempts.py
  examples:
    - title: Start the history of a loop
      path: examples/canonical_subgraph.json
---

# Remember the attempts of a loop

GaP keeps the last output of every node and has no counter. A loop that needs
to remember more puts this skill at two places:

1. `begin`, once before the loop, with only `attempts`. Its outputs are the
   empty values of the first visit.
2. `remember`, on the edge from the placement check to the next grasp choice.

A top-level subgraph input that its call site leaves out, or whose `$ref`
names a node that has not run, takes the latest output of the same name. So
`remember` declares `history_json`, `tried`, `seen_at` and `hand_offset` without
passing them, and finds first `begin`'s and later its own. The other inputs are passed as
`{"$ref": "grasp._exit"}`, `{"$ref": "choose.grasp_point"}` and so on, and
fall back to `begin`'s empty values until those nodes have run.

`history_json` is a list, newest last, of `grasp_point`, `hand_point` (where
the hand closed), `close_heading_deg`, `tilt_deg`, `preshape`, `outcome`,
`opening_m` and `object_position` (where the object was seen before that
attempt). `outcome` is the exit of the grasp, or of the place step if the
grasp held. `released` in the history therefore means that the object left
the hand and was then seen somewhere else. A choice that found nothing to try
uses up an attempt and adds no entry.

`hand_offset` is where the hand really is, seen from where the arm reports it.
`begin` takes a known value as input. After a closing that touched the object
and let go of it within `reach_m`, it is corrected along the closing axis:
jaws centre what they close on, so the object's new position shows where they
were. The next attempt then does not repeat a constant error. `still` is the
0 from which `clearing-the-view-with-yam` starts to count. `was_put` and
`looks_json` are start values for `verifying-placement-from-rgbd`.

## Several objects in one graph

A graph that moves one object after another visits the same `remember` node
for each of them, and its last output is still the history of the object
before. `subject` names what the loop is working on now, for example
`subject` of `moving-several-objects-one-at-a-time`. `subject_was` is the
subject the incoming history belongs to: pass `""` at `begin` and leave it
out at `remember`, so it takes this skill's own last output. When the two
differ, the history and the count start again and `hand_offset` starts from
`start_offset`. Without `subject` nothing changes.
