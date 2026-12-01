---
name: n3d-vlm
description: N3D-VLM (Qwen2.5-VL-7B with a point-cloud encoder) run locally on a GPU over one RGB-D frame - metric 3D boxes of the objects a question names (camera frame, metres) and its spatial-reasoning answer (distances, sizes, which is in front). Use when a perceive stage wants a 3D box of a described object, or a rough metric spatial answer, from the robot's own depth instead of a monocular estimate; on our wrist frames its numbers are not better than a plain VLM (see Results).
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: perception
  tags: [perception, 3d, grounding, spatial-reasoning, metric, rgb-d, gpu]
  hub:
    stage: perceive
    embodiments: [any]
    version: 0.1.0
    weights:
      uri: hf://yuxinhk/N3D-VLM@7970ecf8d93b1d504788dc2a4e3adeb5e8b2101a
      sha256: d67e72359b6fbbaa308112fed0bb1171cb3c891a6c44793a4ad674cda0efe555
      license: Apache-2.0
    provenance:
      authors: [Yuxin Wang, et al.]
      code: https://github.com/W-Ted/N3D-VLM/tree/17ebc91844b7b19c1343f715bb85992164e357a5
      upstream_license: Apache-2.0
      paper: https://arxiv.org/abs/2512.16561
    notes: Runs upstream demo.py in a subprocess (model reloaded per call, ~1 min); pass all questions about a frame in one call.
gap:
  requires: {gpu: true, weights: true}
  serving:
    command: ["python", "-m", "gap_core.rpc.server", "--bundle", "n3d-vlm"]
    protocol: stdio-msgpack
    requires_gpu: true
  tools:
    - n3d-vlm.ask: Spatial / metric answers about one RGB-D frame plus the metric 3D boxes N3D-VLM grounded for them.
    - n3d-vlm.locate: Metric 3D boxes (camera frame, metres) of a described object from one RGB-D frame.
---

# n3d-vlm

[N3D-VLM](https://github.com/W-Ted/N3D-VLM) ("native 3D grounding" VLM,
Apache-2.0; checkpoint [yuxinhk/N3D-VLM](https://huggingface.co/yuxinhk/N3D-VLM),
Qwen2.5-VL-7B base) answers in two stages: it first writes a metric 3D box
for each object the question refers to, then reasons over those boxes
(differences of centres, Euclidean distances) to the answer.

| tool | returns |
| --- | --- |
| `n3d-vlm.ask(image, depth, intrinsics, questions)` | per question `{answer, boxes, grounding, timing}` |
| `n3d-vlm.locate(image, depth, intrinsics, query)` | `boxes` for "Where is the *query*?" |

A box is `{label, center_m, size_m, yaw_rad, pixel}`: `center_m` in the
OpenCV camera frame (x right, y down, z forward, metres), `size_m` upstream's
(scale_x, scale_y, scale_z), `pixel` the centre in the image. `label` is the
model's own category ("pen/pencil", "marker"), not the question's words.

```python
res = ctx.tool("n3d-vlm.ask", image=cam["rgb"], depth=cam["depth"],
               intrinsics=cam["intrinsics"],
               questions=["How far is the red mug from the camera?"])[0]
res["answer"], res["boxes"]
```

## How it runs

Upstream's `demo.py` at the pinned commit (cloned with its MoGe submodule into
`~/.cache/roboskillhub/n3d-vlm/`, or `N3D_VLM_SRC`) is run in a subprocess on
the frames, so the prompts, the box tokenisation and the two generations are
upstream's. Changes: the point cloud comes from the caller's depth (upstream
estimates one with MoGe-2 when the `.npz` is missing; the layout is the same:
x left, y up, z forward, a validity channel, intrinsics divided by the image
size), `rerun` is a no-op module, and numpy prints scalars the 1.x way
(numpy 2 writes `np.float64(0.12)` into upstream's second-stage prompt and the
reasoning turns to garbage). Decoding samples (temperature 0.6), as upstream.
About 37 GB of GPU memory and 2 min for 11 questions on an RTX PRO 6000 (model load included); the 16 GB checkpoint downloads on first use.

## Results

11 questions on 3 real wrist RGB-D frames of the YAM pen station (640x480,
D405 depth, 2026-11-30). Ground truth: the holder's hole pitch 20.2 mm and the
Expo marker's 16.5 mm diameter (measured parts), camera distance and which is
closer from the frame's depth (20th percentile over the object's region).
N3D-VLM got that depth as its point cloud; Azure (`vlm`, provider azure) and
Gemini-ER (`gemini-er`, gemini-robotics-er-2-preview) got the RGB image and the
focal lengths, and were asked for a bare number. One sample each (N3D-VLM samples).

| question (n) | ground truth | N3D-VLM answer | N3D-VLM 3D box | Azure | Gemini-ER |
| --- | --- | --- | --- | --- | --- |
| hole pitch, mm (3) | 20.2 | 1430 / 270 / 240 (mean abs err 627) | - | 20 / 25 / 30 (4.9) | 20 / 24 / 25 (2.9) |
| marker diameter, mm (2) | 16.5 | 200 / 160 (164) | 28 / 54, smallest box side (24) | 18 / 18 (1.5) | 19 / 19 (2.5) |
| holder to camera, mm (3) | 294 / 197 / 213 | 260 / 160 / 90 (65) | 662 / 546 / no box (359) | 300 / 260 / 300 (52) | 500 / 380 / 450 (209) |
| which is closer (3) | depth order | 3 / 3 | 1 / 1 decidable | 3 / 3 | 2 / 3 |

N3D-VLM is not better than either baseline here. Its millimetre sizes are off
by 10x and more (it treats the hole pitch as a distance between objects, once
grounding "millimeters" as an object). Its 3D boxes are often on the right object
in the image (the centre pixel inside the asked-about object's hand-drawn
region in 5 of the 8 one-object questions; both objects of the closer question
only in frame 1) but their depth is 2.2-3.6x too far although it was given
metric depth, so box sizes and centres are not metric on
this close-range wrist view. Its camera-distance answers were in fact
distances between two objects it grounded, close to the truth by chance in two
frames. It answers "Which is closer: A or B?" as yes/no about A ("Yes, it is
in front of marker."), read that way it got 3 of 3. Use it for a coarse 3D box
or a front/behind call; measure millimetre sizes from depth (or ask a plain
VLM, which was within 10 mm).
