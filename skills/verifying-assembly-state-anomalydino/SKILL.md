---
name: verifying-assembly-state-anomalydino
description: Checks whether the current frame still looks like the good state
  of an assembly step, from 1-16 reference frames of the same view taken when
  that step succeeded - AnomalyDINO's few-shot anomaly score (every DINOv2
  patch of the frame matched to its nearest reference patch, image score =
  mean of the top 1 % cosine distances), with a patch heatmap and the most
  anomalous pixels; the threshold comes from the references' own
  leave-one-out scores. No training, no item masks. Routes normal /
  anomalous / unscorable. Use when a LEGO step, a domino segment or a jigsaw
  region has just been finished and a cheap whole-view "anything wrong
  here?" is wanted beside a geometric check; it misses small shifts.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: verification
  tags: [verification, anomaly-detection, few-shot, dinov2, lego, domino, jigsaw]
  hub:
    stage: verify
    embodiments: [any]
    version: 0.1.0
    tasks: [lego, domino, jigsaw]
    provenance:
      authors: [Simon Damm, Mike Laszkiewicz, Johannes Lederer, Asja Fischer]
      code: https://github.com/dammsi/AnomalyDINO/tree/dd35b0f1f6ff6146d196fe4efd3457a58ebcb1e0
      upstream_license: Apache-2.0
      paper: https://arxiv.org/abs/2405.14529
gap:
  allowed_tools:
    - robot.get_observation
    - dinov2.embed_patches
  required_inputs: {}
  # references (list of RGB / CameraFrame / Observation, required by the script; gap has no list
  # type, so it is wired from a script node). Optional: observation (Observation / CameraFrame / RGB; default a fresh robot.get_observation),
  # camera, box [x1, y1, x2, y2] px, threshold, top_fraction, loo_margin, min_threshold, image_size.
  produces_outputs:
    score: float
    threshold: float
    camera: string
    model: string
  exit_conditions:
    normal: The image score is at most the threshold (references' max leave-one-out score x 1.25, at least 0.05; 0.2 with one reference).
    anomalous: The image score is above the threshold; top_patches_px gives where.
    unscorable: No RGB in the current frame, no usable reference, or dinov2.embed_patches failed.
  canonical_scripts:
    - score_anomaly: scripts/score_anomaly.py
  examples:
    - title: Check the board against frames saved after the step succeeded
      path: examples/canonical_subgraph.json
---

# verifying-assembly-state-anomalydino

[AnomalyDINO](https://arxiv.org/abs/2405.14529) (WACV 2025): few-shot anomaly detection by
nearest-neighbour matching of DINOv2 patch features. Here the "nominal" images are frames of the
same view saved right after the same step succeeded (or renders of it).

## What it does

1. Takes the current frame (`observation`, default a fresh `robot.get_observation`; `camera`
   picks one) and every reference (RGB arrays, CameraFrames or Observations of that camera).
2. Encodes each with `dinov2.embed_patches` (the frame or `box` of it stretched to
   `image_size` 448 -> a 32 x 32 patch grid; unit vectors).
3. Each current patch's anomaly is `1 - cos` to its nearest reference patch (the upstream
   `L2_normalized` metric, k = 1); the image score is the mean of the top 1 % (`mean_top1p`).
4. Threshold: with >= 2 references, each reference is scored against the others and the
   largest score x `loo_margin` (1.25) is used, floored at 0.05; with one, 0.2. Pass
   `threshold` to fix it.

## Changes from the source

- faiss replaced by a numpy matrix product (banks of a few thousand patches).
- No masking of the background (upstream's PCA / zero-shot mask is for object-centric MVTec
  images; a board view is all foreground) and no rotation augmentation of the references
  (the view is fixed: record the viewing pose).
- Upstream gives no decision threshold (it reports AUROC); the leave-one-out threshold is ours.
- Patch tokens come from the hub's `dinov2` tool (new `dinov2.embed_patches`, facebook/dinov2-base,
  upstream uses dinov2_vits14 / vitb14 from torch.hub).

## Measured

See the PR / below for the synthetic-board comparison with
detecting-disturbed-pieces-by-snapshot-diff (`tests/bundles/_anomalydino_eval.py`).
