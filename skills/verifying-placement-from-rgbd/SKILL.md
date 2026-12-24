---
name: verifying-placement-from-rgbd
description: Decide from fresh camera measurements whether an object is inside (or clear of) a container, and otherwise say where it is now and at which heights to pick and place it again. Use after a release, and at the top of a pick and place loop, with the outputs of locating-tabletop-targets for the object and for the container.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: verification
  tags: [placement, verification, rgb-d, container, retry]
  hub:
    stage: verify
    embodiments: [yam_captured]
    tasks: [pick-place]
    version: 0.1.0
    provenance:
      authors: [runtime-si]
gap:
  requires: {connector: [robot.grasp_frame, robot.wait_steps]}
  allowed_tools: [robot.get_ee_pose, robot.grasp_frame, robot.wait_steps]
  required_inputs:
    target_obb: OrientedBoundingBox
    points_json: string
    top_z: float
    support_z: float
    container_obb: OrientedBoundingBox
    opening_center: Vec3
    rim_z: float
  produces_outputs:
    object_position: Vec3
    offset_m: float
    inside_share: float
    hover_z: float
    lift_z: float
    travel_z: float
    bottom_z: float
    release_point: Vec3
    rest_z: float
    carry_point: Vec3
    neighbours_json: string
    put: bool
    looks_json: string
    reason: string
  exit_conditions:
    placed: At rest, the object lies in the container with its middle below the rim, or is clear of it when the goal is outside.
    moving: It lies there or still higher on the rim or the contents, and no earlier look saw it at the same spot.
    fell_in_place: It rests there, but the last attempt lost it on the way and did not release it.
    not_placed: The object was seen elsewhere. The outputs say where it is and how to go again.
    unseen: The object or the container had no usable measurement.
  canonical_scripts:
    - verify_placement_rgbd: scripts/verify_placement_rgbd.py
  examples:
    - title: Judge a placement from two located objects
      path: examples/canonical_subgraph.json
---

# Verify a placement from RGB-D

The skill moves nothing. `locating-tabletop-targets` looks twice, once for the
object and once for the container, and this script compares the two results.
One set of nodes then serves as the first look and as the check after the
release: an object already in place ends the graph, and one that was dropped,
rolled away or landed beside the container leads to the next attempt from its
new position.

`where` is `place` of `locating-tabletop-targets`, which says whether the
object lies `in` the container, on its `rim`, `beside` it or `away`. Without it, the object's centre
has to be over the opening and below the rim, with half of its seen points over
the container.

`goal` is `inside` (default) or `outside`. For `outside` an object `away`
from the container is clear of it. One `beside` it has to be 1 cm (`apart_m`)
from the container's seen points in plan. Points on the object itself do not
count, since pixels on its edge can pass for the container's. Without
`container_points_json` it has to be clear of the box around the container.

- `hover_z` is the world TCP height 3 cm (`clearance_m`) above the object and
  what stands within 8 cm (`beside_m`) of it.
- `lift_z` is high enough for the lower half of an object held at its middle to
  pass 2 cm (`finger_clearance_m`) over the rim and over whatever
  `obstacles_json` shows on the way to the release. An arm parked elsewhere
  over the table does not count.
- `carry_point` is the TCP over the release at that height, for
  `ranking-yam-grasps-from-points`. `travel_z` is the height at which the lowest
  point of a carried object crosses the rim. `bottom_z` is the object's lowest
  point, which is not the table's for one lying in a container.
- `release_point` is the TCP for the release. `container_points_json` and
  `contents_json`, the container's own points and what else was seen there, say
  where in the opening the object would come to rest lowest, next to what lies
  there already. An empty container gives its middle. A round or flat object
  can roll or tip where it lands, so the hand goes down to the rim or the
  contents near it, and 3 cm (`reach_in_m`) further with room for the open
  hand (`open_hand_m` to each side). An object more than twice as long as it is
  wide is let go from the height of the crossing, over the middle when it lies.
  One that stands is let go a third of the way to the edge, on the side away
  from the arm. The hand leans outward there, so the object's top points back
  to the arm and it falls across the container. Over the middle it often falls
  against the wall and slides down for up to a minute. `rest_z` is the
  height at which its underside comes to rest. For `outside` it is the
  point around the container that has room for the object on the table
  (`table_json`, the outline the cameras saw) and is nearest to the arm's
  shoulder.
- `choose_exit` is the last exit of the grasp choice. After `none_reachable`
  the release is over the middle and the crossing as low as the rim allows,
  since the reach for the better release may be what was missing.
- `neighbours_json` is `obstacles_json` without the arm's own hand, which can be
  parked near the object and leaves with the arm.

`looks_json` is this skill's own output of the look before and lists where the
object was seen. Within `rest_m` in plan and `level_m` in height of any of
them, the object is at rest: something that creeps does not come back, while a
single look can be off by a centimetre. `grasp_exit` and `place_exit` are the
exits of the last attempt. An object that was lost on the way and happens to lie in the
container is reported as `fell_in_place`, since no placement was made. `put`
says which of the two it was, and as `was_put` of the next look it stands
through a grasp that closed on nothing.

A round object can rock on the spot, which two looks from above do not show. In
simulation 5 of 300 trials reported a placement while the object still rocked
or crept, and three of the four apples among them lay still within 4 s. `hold_steps` (steps of
20 ms, default 0) is how long the skill waits before it says `placed`.

The arm has to be out of the cameras' view, since a hand over the container
hides what is in it. The verdict comes from what the cameras see from above.
It does not measure whether the object still moves or touches the gripper.
