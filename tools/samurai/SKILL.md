---
name: samurai
description: SAMURAI single-object video tracking - SAM 2.1 weights with a
  Kalman-filter motion model that picks among SAM's candidate masks and a
  motion-aware memory that keeps unreliable frames out of the memory bank;
  zero-shot, forward through a recorded clip from one box, in tools/sam2's
  track shape. Use when one part must be followed through fast motion or
  past look-alike parts (a held pen tip among other pens, a brick among its
  twins) where plain sam2.track jumps to a neighbour.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: perception
  tags: [perception, tracking, video-segmentation, sam2, samurai, gpu]
  hub:
    stage: perceive
    embodiments: [any]
    version: 0.1.0
    tasks: [pick-place, insertion, sorting]
    weights:
      uri: hf://facebook/sam2.1-hiera-base-plus@b7320756a13354e7530a63935656d35b2f91a290
      sha256: 0b0e295a0327dd8abba4d777c27f580ae570b4e08c3d658dbb3495299dc83e3d
      license: Apache-2.0 (model card); -large / -small / -tiny at pinned commits with GAP_SAMURAI_MODEL
    provenance:
      authors: [Cheng-Yen Yang, Hsiang-Wei Huang, Wenhao Chai, Zhongyu Jiang, Jenq-Neng Hwang]
      code: https://github.com/yangchris11/samurai/tree/76ba195984892b0d1e3db5d9c9f90bb62175680a
      upstream_license: Apache-2.0
      paper: https://arxiv.org/abs/2411.11922
gap:
  requires: {gpu: true, weights: true}
  serving:
    command: ["python", "-m", "gap_core.rpc.server", "--bundle", "samurai"]
    protocol: stdio-msgpack
    requires_gpu: true
  tools:
    - samurai.track: Track one object forward through a recorded clip from a box; per-frame boxes and presence (sam2.track's shape).
---

# samurai

[SAMURAI](https://github.com/yangchris11/samurai) runs SAM 2.1 unchanged
but for two steps of the video predictor:

- **Mask selection.** SAM proposes three masks per frame. A constant-velocity
  Kalman filter on the box (x, y, aspect, height) predicts where the object
  should be; the chosen mask maximises `0.25 * IoU(predicted box, mask box)
  + 0.75 * SAM's predicted IoU` (`kf_score_weight` 0.25 in the
  `configs/samurai/` files) once the track has been stable for 15 frames
  with mask IoU over 0.3. A look-alike next to the target scores high on
  SAM's IoU but low on motion, so it loses.
- **Memory selection.** A frame enters the memory bank only when its mask
  IoU > 0.5, object score > 0 and Kalman score > 0, so frames where the
  mask jumped to a distractor do not teach the tracker the distractor.

This bundle installs upstream's `sam2` fork pinned by commit and calls it as
upstream's `scripts/demo.py` does; the checkpoint is the Hugging Face
`facebook/sam2.1-hiera-*` file at a pinned commit (the same weights as
tools/sam2).

```python
r = ctx.tool("samurai.track", frames=clip, box=first_box)  # sam2.track's result shape
lost = [i for i, p in enumerate(r["present"]) if not p]
```

## Tools

| call | gives |
| --- | --- |
| `samurai.track(frames, box, prompt_frame=0, return_masks=False)` | `{boxes, present, confidence, area_px, masks, prompt_frame, seconds}`, as `sam2.track`; frames before `prompt_frame` are absent |

Differences from `sam2.track`: a box prompt only (upstream's interface),
forward only (the Kalman filter is causal), `confidence` is the sigmoid of
the mean mask logit (upstream's propagation does not return the occlusion
head's score).

## Install

```bash
uv sync --project tools/samurai     # SAMURAI's sam2 fork (builds its CUDA extension if a toolkit is present)
```

Env: `GAP_SAMURAI_MODEL` (`base_plus` default, `large`, `small`, `tiny`),
`GAP_SAMURAI_DEVICE` (default `cuda`).

## Measured

Not yet: no GPU host was available (the GCP pool could not be started,
gcloud reauthentication failed; the AutoDL hosts timed out). The planned
check: the recorded pen-station videos (`yam_gap/pens/runs/*/videos`, real
station, several look-alike pens), one pen boxed on the first frame,
SAMURAI against `sam2.track` on identity switches (the box jumping to
another pen, from hand labels every 10 frames) and lost frames. CPU unit
tests cover the contract with the predictor faked
(`tests/bundles/test_samurai.py`).

## Gotchas

- Frames are written to a temporary JPEG folder (upstream's loader input):
  long clips cost disk and time; send the part of the clip that matters.
- The Kalman filter assumes smooth image motion: a camera that jumps (a
  wrist camera during a fast move) breaks the prediction the same way it
  helps on a fixed camera.
- `sam2` is also the name of upstream Meta's package: the bundle's own
  environment must not have both installed.
