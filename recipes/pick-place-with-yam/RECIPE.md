---
name: pick-place-with-yam
description: Pick up a tabletop object with a YAM arm and put it down at a specified point. Use when the world box, transfer heights and destination are known, for example to place a block in a tray or a banana in a bowl.
license: Apache-2.0
metadata:
  hub:
    version: 0.1.0
    embodiments: [yam_captured]
    tasks: [pick-place]
    tier: camera_only
recipe:
  inputs:
    target_obb: OrientedBoundingBox
    hover_z: float
    lift_z: float
    travel_z: float
    release_point: Vec3
  start: propose
  nodes:
    propose: {skill: proposing-short-axis-grasps}
    choose: {skill: selecting-a-yam-grasp}
    grasp: {skill: grasping-with-yam}
    place: {skill: placing-with-yam}
    released: {end: success}
    incomplete: {end: failure}
  routes:
    propose: {proposed: choose, declined: incomplete}
    choose: {selected: grasp, none_reachable: incomplete}
    grasp: {possible_hold: place, empty: incomplete, slipped: incomplete, unverified: incomplete, rejected: incomplete}
    place: {released: released, slipped: incomplete, not_released: incomplete, unverified: incomplete, rejected: incomplete}
---

# Pick and place with one YAM arm

The box comes from perception or a supplied task. Use world metres, half
extents and a wxyz quaternion. The three heights are absolute TCP heights.
The release point is the TCP position for opening the jaws.

The proposal produces `positions_json` and `close_heading_deg`. The selector
uses these together with the approach and lift heights. Its `grasp_point`
and chosen heading go to the grasp script on the same arm. The place script
uses the grasp result’s `contact_opening` to detect loss of contact,
carries with the measured wrist rotation and withdraws after opening.

The success exit describes the observed hand motion. A camera view or an
independent simulator measurement can verify the object's final location.
