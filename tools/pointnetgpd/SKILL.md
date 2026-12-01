---
name: pointnetgpd
description: Proposes and checks 6-DoF parallel-jaw grasps on one object's
  world point cloud with PointNetGPD (lianghongzhuo/PointNetGPD) -- GPG
  candidates from surface normals and the principal axis, kept only when the
  YAM linear_4310's fingers and palm are collision free and the fingertips
  clear the table, scored by the points inside the closing region (the
  3-class PointNet, CPU, or a geometric score without torch). Use when a pick
  of a thin or long part -- a pen, a marker, a peg -- needs grasps checked
  against the real finger geometry on a sparse depth cloud, with the target
  already segmented (a mask's depth back-projected) and the table height
  known; `pointnetgpd.check` grades any other proposer's pose the same way.
license: MIT
compatibility: requires gap>=0.1
metadata:
  category: perception
  tags: [perception, grasping, propose, point-cloud, cpu]
  hub:
    stage: propose
    embodiments: [any]
    tuned_on: [yam_i2rt]
    tasks: [pick-place, insertion]
    version: 0.1.0
    weights:
      uri: https://raw.githubusercontent.com/lianghongzhuo/PointNetGPD/23d939228db07c34923104f7f66b2b5cce6dcf51/data/pointnetgpd_3class.model
      sha256: 5b7dea7f269c6345cb2ed862449c257fffa6dc6ffc459f1ec9b853971b035d61
      license: MIT (shipped in the repository; trained on YCB objects with a Robotiq-85 hand)
    provenance:
      authors: [Hongzhuo Liang, Xiaojian Ma, Shuang Li, Michael Görner, Song Tang, Bin Fang, Fuchun Sun, Jianwei Zhang]
      code: https://github.com/lianghongzhuo/PointNetGPD/tree/23d939228db07c34923104f7f66b2b5cce6dcf51
      upstream_license: MIT
      paper: https://arxiv.org/abs/1809.06267
    notes: The network was trained on Robotiq-85 closing regions; on the linear_4310's region (94 mm open, 74 mm deep) its score is out of distribution (see Measured).
gap:
  requires: {weights: true}
  serving:
    command: ["python", "-m", "gap_core.rpc.server", "--bundle", "pointnetgpd"]
    protocol: stdio-msgpack
  tools:
    - pointnetgpd.propose: Ranked 6-DoF grasps (fingertip-line centre, approach, closing axis, rotation, width, closing heading, scores) on a segmented world point cloud, YAM linear_4310 geometry by default.
    - pointnetgpd.check: Whether one hand pose is a valid grasp of a cloud (collision, table, points between the fingers, span), with the reasons.
---

# pointnetgpd

[PointNetGPD](https://github.com/lianghongzhuo/PointNetGPD) (Liang et al.,
ICRA 2019; MIT, model shipped in the repo) as one tool. Upstream samples GPG
candidates, crops the points inside the hand's closing region in the hand
frame and classifies them with a PointNet (3 classes; class 2 = good). The
idea that matters for thin parts is the crop: a candidate is judged by what
would actually be between the fingers, so a 10-18 mm pen seen by a wrist
camera as a few hundred points is still scored.

| call | gives |
| --- | --- |
| `pointnetgpd.propose(points, table_z=z, gripper=hand)` | up to `n` collision-free grasps, best first |
| `... score="geometry"` | no torch: centred, deep, well-filled closing region |
| `... gripper={...}` | **required**: the robot's hand, `max_opening` (or describe_gripper's `span_m`), `finger_length`, `palm_depth`; a missing field raises naming it |
| `pointnetgpd.check(points, position, approach, closing_axis, table_z=z)` | `valid`, `reasons` (`collision`, `table`, `few_points`, `too_wide`) |

Hand frame: x = approach, y = closing axis, z = minor axis; `position` is the
middle of the fingertip line (the tool centre is ~10 mm behind it on the
linear_4310). For `robot.grasp_frame`, pass `close_heading_deg`; for a
full-pose arm, `rotation` (columns = the three axes).

## Gripper geometry (example: a YAM linear_4310; pass your robot's)

| key | value | from |
| --- | --- | --- |
| `max_opening` | 94 mm | blade-tip gap at full open: each finger slides 0-47.5 mm (`joint7`/`joint8` range in i2rt's `linear_4310.xml`) |
| `finger_width` | 15.5 mm | blade at the tip, minor axis |
| `finger_thickness` | 3.9 mm | blade at the tip, closing axis |
| `finger_length` | 74 mm | inner face clear from the tip back to the finger yoke's crossbar |
| `palm_depth` | 81 mm | crossbar to the top of the gripper housing |

These are the i2rt blade fingers, which the twin models. A station fitted with
other fingers (the fin-ray pair) opens less and reaches further past the tool
centre; pass `describe_gripper` there.

Upstream's Robotiq-85 values (85 mm opening, 25.5 mm fingers) were what the
network saw in training.

## Measured

Recorded real pen frames (`~/yam_gap/pens/runs/*/pen_*_black_*.npz`, wrist
D405-class camera, Expo markers and pens lying on the table), every 6th frame,
20 frames. The pen is the most elongated connected blob 4-30 mm above the
table (`eval_pens.py`); each proposer's pose is graded by `check_grasp` with
the earlier defaults (47.5 mm opening, 20 mm fingers, 15 mm palm; not re-run
with the measured geometry above) (`n_samples=60`, 1500 points per pen, CPU).

| proposer | top-1 valid | notes |
| --- | --- | --- |
| this tool, `score="network"` | 9 / 14 | all 9 close at > 60 deg to the pen's axis; 387 of 3279 candidates valid |
| this tool, `score="geometry"` | 9 / 14 | same set: the network did not change which grasps are valid |
| short-axis on the cloud's box (`proposing-short-axis-grasps`' rule, centre station) | 4 / 14 | 6 / 14 with any of its 3 stations; every failure `not_antipodal` |

6 of 20 frames gave no pen blob (the segmentation, not the tool). The
grading check is this tool's own, which the sampler optimises for, so the
comparison favours it. The network's top-1 "good" probability is saturated
(median 0.993, min 0.89): on the linear_4310's closing region it does not
discriminate, so rank by `geometry_score` when that matters. ~3 s a frame
on 2 CPU threads. No twin pick was run for this version.

## Licence

Code and checkpoint MIT (`LICENSE.PointNetGPD`). The model was trained on
grasps generated on YCB meshes.

## When it is the wrong tool

- No segmentation: it grasps whatever cloud it is given, table included
  if `table_z` is unset.
- Objects wider than the opening, or flat parts lower than the fingertips can
  reach above the table (`table` reason): use a side or flat-object grasp.
