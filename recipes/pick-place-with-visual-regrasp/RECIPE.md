---
name: pick-place-with-visual-regrasp
description: Put a tabletop object into (or take it out of) an open container with one YAM arm from the overhead RGB-D cameras alone, checking with the cameras after every release and trying again from a fresh look after an empty grasp, a slip, a rejected move or an object that ended up elsewhere. Use when positions are unknown, objects may move during the run, and one grasp may not be enough, for example to put an apple or a banana in a bowl.
license: Apache-2.0
metadata:
  hub:
    version: 0.2.0
    embodiments: [yam_captured]
    tasks: [pick-place]
    tier: camera_only
recipe:
  inputs:
    target_json: string
    container_json: string
    goal: string
    attempts: int
    prior_json: string
    clear_z: float
    hand_offset: Vec3
  start: begin
  nodes:
    begin: {skill: remembering-grasp-attempts, note: The empty history of the first visit.}
    find_target: {skill: locating-tabletop-targets}
    find_container: {skill: locating-tabletop-targets}
    check: {skill: verifying-placement-from-rgbd, note: The first look and the check after a release are the same nodes.}
    remember: {skill: remembering-grasp-attempts, note: Adds how the last attempt ended.}
    choose: {skill: ranking-yam-grasps-from-points}
    seat: {skill: seating-an-upright-object-along-the-pads, note: Leaves the chosen grasp as given unless the object is thin and upright.}
    grasp: {skill: grasping-with-yam}
    place: {skill: placing-with-yam}
    clear_view: {skill: clearing-the-view-with-yam}
    placed: {end: success}
    fell_in_place: {end: failure, note: "The object is where it should be, but it was lost on the way there and not placed."}
    out_of_attempts: {end: failure}
    no_next_step: {end: failure, note: "The arm is out of the way already, and still an object is unseen or no grasp is left."}
  routes:
    begin: {again: find_target, spent: out_of_attempts}
    find_target: {located: find_container, not_found: clear_view, ambiguous: clear_view}
    find_container: {located: check, not_found: clear_view, ambiguous: clear_view}
    check: {placed: placed, fell_in_place: fell_in_place, moving: clear_view, not_placed: remember, unseen: clear_view}
    remember: {again: choose, spent: out_of_attempts}
    choose: {selected: seat, none_reachable: clear_view, exhausted: clear_view}
    seat: {seated: grasp, as_given: grasp}
    grasp: {possible_hold: place, empty: clear_view, slipped: clear_view, unverified: clear_view, rejected: clear_view}
    place: {released: clear_view, slipped: clear_view, not_released: clear_view, unverified: clear_view, rejected: clear_view}
    clear_view: {cleared: find_target, waited: find_target, already_clear: no_next_step, rejected: find_target}
---

# Pick and place with a visual regrasp

The graph is one loop. Every pass looks at the object and the container,
compares them, and acts only if the object is not where it should be:

    look -> check -> remember -> choose -> seat -> grasp -> place -> clear the view -> look

Success is therefore always something the cameras saw after the arm had left,
twice at the same spot and 6 s apart, since a fruit can take a few seconds to
roll or slide. The arm then keeps still for 5 s more, in which one that rocks
on the spot comes to rest. An object that was lost during the carry and fell into
the container ends the loop too, but at `fell_in_place`, not as a success.
A missed grasp, an object that slipped or rolled and a container that was
moved all lead back to the same first node, and the next attempt uses the new
measurement and the history of the earlier ones.

The loop ends in one of three ways. `check` sees the object at rest in place. All
`attempts` are used and the last look still shows it elsewhere. Or an object
is unseen, or no grasp fits, is reachable and has not failed yet, although the
arm is at home and has waited a few times for things to come to rest. With the arm still over the table the same result leads to
`clear_view` first, since the hand itself may be what hides or blocks it.

What the way back has done in simulation (2026-12-23, 15 N per finger, an apple and
a pen, three starts each, one disturbance per trial):

| disturbance | placed in the end |
| --- | --- |
| the hand stands 7 cm off for the first grasp | 6 of 6 |
| the object is moved 6 cm before the first approach | apple 3 of 3, pen 0 of 3 |
| the container is moved 9 cm after the first grasp | 5 of 6 |
| the arm starts in the cameras' way | 3 of 3 (from the other three it cannot stand there) |

An object let go in the middle of the carry fell into the container in all 6
trials, which the graph does not report as a success.

`seat` stands between the choice and the grasp since 0.2.0 (2026-12-23). It moves the
pinch on a thin upright object along the finger, so that the object sits on the middle of
the pads, and the grasp takes its tool point from it. Everything else the grasp is given
stays the choice's. On anything wider than a pad it returns the choice as given. In
simulation (2026-12-23, 15 N per finger, starts no choice was made on, done of 60 on a
marker over three conditions) the loop placed 49 without it and 57 with it. On an apple, a
banana and a ring it left every grasp as given and the results did not change. It has not
run on a robot. The numbers are in `seating-an-upright-object-along-the-pads`.
The pen that was moved fell over at the first, empty pinch. Once the cameras did
not see it any more. Twice they did, and none of 9 pinches held it lying down.

## Inputs

- `target_json`, `container_json`: what the two things look like, in the
  format of `locating-tabletop-targets`.
- `goal`: `inside` or `outside`.
- `attempts`: how often a grasp is chosen before giving up.
- `prior_json`: grasps that worked on this object in offline trials, `{}` if
  there are none.
- `hand_offset`: where the hand really is, seen from where the arm reports it,
  zero if unknown. The loop corrects it from attempts that touched the object.
- `clear_z`: world height to which the hand rises before it goes home.

## Wiring

Each node is a subgraph with one script. This table holds the inputs each call
site passes. `in.` names an input of the recipe. `null` means that the
subgraph declares the input and the call site leaves it out, so that it takes
the latest output of that name: first `begin`'s, then `remember`'s own.

```json wiring
{
  "begin": {
    "attempts": {"$ref": "in.attempts"},
    "hand_offset": {"$ref": "in.hand_offset"}
  },
  "find_target": {
    "appearance_json": {"$ref": "in.target_json"},
    "container_json": {"$ref": "in.container_json"}
  },
  "find_container": {"appearance_json": {"$ref": "in.container_json"}},
  "check": {
    "target_obb": {"$ref": "find_target.target_obb"},
    "points_json": {"$ref": "find_target.points_json"},
    "obstacles_json": {"$ref": "find_target.obstacles_json"},
    "top_z": {"$ref": "find_target.top_z"},
    "support_z": {"$ref": "find_target.support_z"},
    "container_obb": {"$ref": "find_container.target_obb"},
    "opening_center": {"$ref": "find_container.opening_center"},
    "rim_z": {"$ref": "find_container.rim_z"},
    "container_points_json": {"$ref": "find_container.points_json"},
    "contents_json": {"$ref": "find_container.obstacles_json"},
    "table_json": {"$ref": "find_target.table_json"},
    "where": {"$ref": "find_target.place"},
    "choose_exit": {"$ref": "choose._exit"},
    "goal": {"$ref": "in.goal"},
    "looks_json": {"$ref": "check.looks_json"},
    "was_put": {"$ref": "check.put"},
    "grasp_exit": {"$ref": "grasp._exit"},
    "place_exit": {"$ref": "place._exit"},
    "hold_steps": 250
  },
  "remember": {
    "attempts": {"$ref": "in.attempts"},
    "history_json": null,
    "tried": null,
    "seen_at": null,
    "hand_offset": null,
    "object_position": {"$ref": "check.object_position"},
    "choose_exit": {"$ref": "choose._exit"},
    "grasp_exit": {"$ref": "grasp._exit"},
    "place_exit": {"$ref": "place._exit"},
    "grasp_point": {"$ref": "choose.grasp_point"},
    "hand_point": {"$ref": "grasp.hand_point"},
    "close_heading_deg": {"$ref": "choose.close_heading_deg"},
    "tilt_deg": {"$ref": "choose.tilt_deg"},
    "preshape": {"$ref": "choose.preshape"},
    "opening_m": {"$ref": "grasp.opening_m"},
    "closed_opening": {"$ref": "grasp.closed_opening"}
  },
  "choose": {
    "points_json": {"$ref": "find_target.points_json"},
    "obstacles_json": {"$ref": "check.neighbours_json"},
    "target_obb": {"$ref": "find_target.target_obb"},
    "support_z": {"$ref": "find_target.support_z"},
    "hover_z": {"$ref": "check.hover_z"},
    "lift_z": {"$ref": "check.lift_z"},
    "carry_point": {"$ref": "check.carry_point"},
    "max_queries": 40,
    "cradle_deg": 0.0,
    "prior_json": {"$ref": "in.prior_json"},
    "history_json": {"$ref": "remember.history_json"}
  },
  "seat": {
    "grasp_point": {"$ref": "choose.grasp_point"},
    "close_heading_deg": {"$ref": "choose.close_heading_deg"},
    "tilt_deg": {"$ref": "choose.tilt_deg"},
    "width_m": {"$ref": "choose.width_m"},
    "top_z": {"$ref": "find_target.top_z"},
    "support_z": {"$ref": "find_target.support_z"},
    "object_position": {"$ref": "check.object_position"},
    "hand_offset": {"$ref": "remember.hand_offset"}
  },
  "grasp": {
    "grasp_point": {"$ref": "seat.grasp_point"},
    "close_heading_deg": {"$ref": "choose.close_heading_deg"},
    "tilt_deg": {"$ref": "choose.tilt_deg"},
    "preshape": {"$ref": "choose.preshape"},
    "hover_z": {"$ref": "check.hover_z"},
    "lift_z": {"$ref": "check.lift_z"},
    "support_z": {"$ref": "check.bottom_z"},
    "arrive_m": 0.003,
    "close_steps": 1,
    "settle_steps": 4,
    "preshape_slack": 0.02,
    "hover_pose": {"$ref": "choose.hover_pose"},
    "centre_pose": {"$ref": "choose.centre_pose"},
    "centre_opening": {"$ref": "choose.centre_opening"},
    "lift_pose": {"$ref": "choose.lift_pose"},
    "hand_offset": {"$ref": "remember.hand_offset"},
    "object_position": {"$ref": "check.object_position"}
  },
  "place": {
    "release_point": {"$ref": "check.release_point"},
    "travel_z": {"$ref": "check.travel_z"},
    "contact_opening": {"$ref": "grasp.contact_opening"},
    "hang_m": {"$ref": "grasp.hang_m"},
    "object_offset": {"$ref": "grasp.object_offset"},
    "floor_z": {"$ref": "check.rest_z"},
    "close_heading_deg": {"$ref": "choose.close_heading_deg"},
    "tilt_deg": {"$ref": "choose.carry_tilt_deg"},
    "carry_pose": {"$ref": "choose.carry_pose"},
    "release_pose": {"$ref": "choose.release_pose"},
    "hand_offset": {"$ref": "remember.hand_offset"}
  },
  "clear_view": {
    "clear_z": {"$ref": "in.clear_z"},
    "settle_steps": 75,
    "wait_steps": 300,
    "patience": 10,
    "still": {"$ref": "clear_view.still"}
  }
}
```

GaP keeps the last output of every node when a conditional edge leads back to
an earlier one. A `$ref` to a node that ran several times reads its latest
visit. A `$ref` to a node that has not run yet fails in a script node, and at
a subgraph's call site falls back to the latest output of the same name. This
is why `begin` provides an empty value for each of them, and why the state is
a node instead of a counter in the engine.

An exception inside `grasp`, `place` or `clear_view`, such as a target out of
reach, takes that skill's `rejected` exit. It is declared as `on_error`.
