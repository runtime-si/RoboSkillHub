---
name: moving-several-objects-one-at-a-time
description: Keep the account of several tabletop objects that each go into or out of a container, hand them one at a time to a pick-and-place loop, enter how each move ended, and look again at what was delivered earlier when something lands beside it. Use to clear a table of fruit into a bowl, sort objects into bins, or run one single-object recipe over a list of objects, with one arm or with each object given to an arm.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: planning
  tags: [multi-object, sequencing, loop, state, pick-place, sorting, bimanual]
  hub:
    stage: plan
    embodiments: [any]
    version: 0.1.0
    tasks: [pick-place, sorting, bimanual]
    provenance:
      authors: [runtime-si]
      paper: "The outer loop of Graph-as-Policy's grocery_packing example (https://github.com/graph-robots/graph-as-policy/tree/main/examples/grocery_packing) and SimEX's look again after each delivery (https://robo-simex.github.io/): reimplemented, no code copied"
gap:
  allowed_tools: []
  required_inputs:
    items_json: string
  # Bound by name from this skill's own last visit: ledger_json. The left_*, right_* and
  # look_* inputs are wired to the nodes that move and look, and fall back to the empty
  # values this skill itself puts out until those nodes have run.
  produces_outputs:
    item: string
    subject: string
    target_json: string
    container_json: string
    goal: string
    ledger_json: string
    report_json: string
    remaining: int
    left_exit: string
    left_position: Vec3
    left_reason: string
    right_exit: string
    right_position: Vec3
    right_reason: string
    look_exit: string
    look_place: string
    look_reason: string
  exit_conditions:
    left: The object named in item goes to the left arm's pick-and-place loop next.
    right: The same for the right arm.
    look: The object named in item was delivered earlier and is looked at once more.
    all_placed: Every object ended where its goal wants it.
    some_left: No object is pending any more and at least one is not in place.
  canonical_scripts:
    - next_object: scripts/next_object.py
  examples:
    - title: Start the account of two fruits for one bowl
      path: examples/canonical_subgraph.json
---

# Move several objects, one at a time

A pick-and-place loop such as `pick-place-with-visual-regrasp` moves one
object and checks it with the cameras. This skill is the loop around that
loop. It has no camera and no arm of its own: it keeps the account and says
what comes next.

## The list

`items_json` is the task, in the order to work through:

```json
[{"name": "mango", "goal": "inside", "arm": "left",
  "target": {"name": "mango", "kind": "object", "colors": [...], "size_m": [...]},
  "container": {"name": "white_bowl", "kind": "container", "colors": [...], "size_m": [...]}}]
```

`target` and `container` are descriptions for `locating-tabletop-targets`.
`goal` is `inside` or `outside`. Each object may have its own container, so
the same list sorts into several bins. `arm` is the arm whose loop gets the
object; without it the input `arm` (`left`) applies. It may be a list, such
as `["right", "left"]`: the first arm named takes the first turn and each
further turn goes to the next, so an object the first arm does not reach is
handed to the other. The order is the
caller's: `ordering-pick-and-place-tasks-for-shortest-travel` can produce it
once positions are known.

## One visit

Each visit enters how the last step ended and then names the next step:

1. A move that ended `placed` or `fell_in_place` makes the object `placed` or
   `dropped_in`. Every object delivered earlier into the same container is
   marked for one more look (`look_again`), since the new one may have pushed
   it.
2. A move that ended any other way leaves the object `pending` and puts it
   behind the others, which may be what was in its way. After `turns` (2)
   turns it becomes `left`.
3. A look that finds the object where its goal wants it confirms it. One
   that finds it elsewhere makes it `pending` again while turns are left. One
   that does not find it leaves it as it was and notes `seen_since: false`,
   because an object under a later one is hidden, not gone.
4. Then: a pending look first, else the first pending object, else the end.

The exit is the next step: `look`, an arm's name, `all_placed` or
`some_left`. `target_json`, `container_json`, `goal` and `subject` go to the
loop or to the look. `subject` is the object's name and turn, new for every
turn; `remembering-grasp-attempts` starts its history again when it changes.

## Wiring

Two nodes of this skill, as `remembering-grasp-attempts` has `begin` and
`remember`: `start` runs once with `items_json`, and `next` runs after every
move and look with

- `ledger_json` left out, so it takes the latest one,
- `left_exit`, `left_position`, `left_reason` from the left arm's loop (its
  exit, and `object_position` and `reason` of its placement check), the same
  for `right_*`,
- `look_exit`, `look_place`, `look_reason` from the look (`route`, `place`
  and `reason` of `locating-tabletop-targets`).

`report_json` lists every object with its status, turns, last position and
last event, for the run's record. `ledger_json` holds the whole history.

## What it does not do

It does not see. Whether an object is in place is what the loop's own check
and the look say. It does not choose an arm from reach: it only goes on to
the next arm an item names once a turn has failed. It does not run two arms
at once: it hands out one object and waits for that loop to end.

## Evaluation

Dated 2026-12-23. The graph is this skill around `pick-place-with-visual-regrasp`,
a mango and an apple into one bowl.

- Simulation, left arm (captured twin of a real YAM station with an apple added, 15 N per
  finger, random layouts): 20 of 20 runs on new starts (`holdout/100..119`)
  ended `all_placed` with both fruits in the bowl, with the look after the
  lift and without it. Median 72 simulated seconds, two closings, no fruit
  lifted again once it lay in the bowl. Before that, 4 of 4 on `train/0..3`.
- Simulation, an arm list per fruit (mango right then left, apple left then
  right): 2 of 4 on `train/0..3`. In both failures the right hand's grip threw
  the mango off the table, once into a state the simulator gave up on. When a
  fruit is gone the loop inside looks for it about eleven times, 69 simulated
  seconds, before this skill moves on. On the real station the right arm is kept above
  100 mm, so two-arm picking is simulation only.
- Hardware, the real station, left arm, one run, from a copy of the hub with
  changes for that station and without the look
  after the lift: the last overhead
  picture shows the mango and the apple in the bowl with the arms at home.
  As reported for that run, the first apple grip closed on nothing and a
  person then moved the apple by hand, after which the loop found it and
  placed it. The station's 3 minute limit ended the run in its last wait, so
  it did not reach `all_placed`. Of its 197.5 s the arm spent 57 s going home
  (three returns of 17 to 20 s), 51 s moving empty, 24 s carrying and 28 s
  waiting. After the mango was delivered no arm moved for 34 s, nine looks
  with waits between them.

Unit tests: `tests/test_next_object.py`.
