---
name: detecting-parts-from-exemplars-sam3
description: Finds every part that looks like a few example boxes in a camera
  frame - and, unlike owlv2's one-box search, not like a few negative boxes -
  with SAM 3's visual-exemplar prompts (sam3.detect_like), returning a box,
  score and mask per part and the count. Use when a graph has one or more
  boxed examples of a part (from a detector, a click, an earlier step) and
  needs all its copies, optionally excluding a look-alike part it has also
  boxed.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: perception
  tags: [perception, detection, few-shot, exemplar, segmentation, lego, domino, jigsaw, sam3]
  hub:
    stage: perceive
    embodiments: [any]
    version: 0.1.0
    tasks: [sorting, domino, lego, jigsaw]
    provenance:
      authors: [runtime-si]
      code: https://github.com/facebookresearch/sam3/blob/b26a5f330e05d321afb39d01d3d4881f258f65ff/sam3/model/sam3_image_processor.py
      upstream_license: SAM License
      paper: https://arxiv.org/abs/2511.16719
gap:
  allowed_tools:
    - robot.get_observation
    - sam3.detect_like
  required_inputs: {}
  produces_outputs:
    count: int
    reason: string
  exit_conditions:
    found: At least min_count (1) parts other than the exemplars scored >= min_score (0.5); `boxes`, `scores`, `masks`, `count`.
    not_found: Fewer parts, no RGB frame, or sam3 failed; `reason` says which.
  canonical_scripts:
    - detect_like: scripts/detect_like.py
  examples:
    - title: Find the copies of one boxed part in the overhead frame
      path: examples/canonical_subgraph.json
---

# detecting-parts-from-exemplars-sam3

Give it boxes around one or more examples of a part (`exemplar_boxes`,
pixels in `camera`'s frame), optionally boxes around parts it must not
return (`negative_boxes`) and a noun phrase (`text`). It returns a box,
score and mask for every other part SAM 3 finds like the examples, and the
count. The exemplars themselves are left out.

SAM 3's promptable concept segmentation takes box exemplars as positive or
negative visual prompts; without text, the tool passes the placeholder
phrase "visual" as upstream does for exemplar-only prompts.

## Why not PiDiViT

This was meant to port PiDiViT (ICCV 2025, Apache-2.0). Its repository
publishes no PiDiViT weights; its README points to DE-ViT's checkpoints
(Google Drive, not on Hugging Face) and it builds on detectron2, which is why
DE-ViT itself was skipped. SAM 3 is the few-shot exemplar detector here with
public weights the hub already uses.

## How it composes

- **Before it**: a box on one or more examples. `owlv2.detect` or
  `mm-grounding-dino` with a text prompt, a pointing VLM + `sam3.segment_point`,
  or an operator click.
- **After it**: the masks go to grasp proposals directly; to name which kit
  part each one is, `segmenting-small-parts-from-a-few-reference-photos`
  classifies masks against labelled references (it labels, this finds).
- **Instead of it**: `detecting-all-like-exemplar` (owlv2 / GeCo exemplar
  search, boxes only, no negative prompts).

## Measured

MEASURED_PLACEHOLDER

## Weights and licence

`facebook/sam3` is gated on Hugging Face. The pool GPU hosts have no HF
token, so `GAP_SAM3_CHECKPOINT` points the `sam3` tool at a local `sam3.pt`:
the eval used the public ModelScope mirror
(`https://www.modelscope.cn/models/facebook/sam3/resolve/master/sam3.pt`,
3,450,062,241 bytes). SAM 3's weights and code are under Meta's SAM License,
as for the existing `sam3` tool. This skill's script is the hub's own code
(Apache-2.0).
