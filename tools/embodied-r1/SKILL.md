---
name: embodied-r1
description: Embodied-R1.5 (Qwen3-VL-8B, Apache-2.0) or Embodied-R1-3B as an
  open, local embodied pointer and step checker - points at the object an
  expression names (REG), the part to act on (OFG, affordance), where the
  manipulated object should go (RRG), or an 8-point visual trace (VTG), and
  answers free-form or yes/no questions about a frame (did the step succeed,
  where did it fail). Use when a workflow needs gemini-er-style pointing or a
  step-success judgment without a hosted API, on a GPU host with ~20 GB free.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: perception
  tags: [perception, pointing, affordance, vlm, recovery, gpu]
  hub:
    stage: perceive
    embodiments: [any]
    version: 0.1.0
    tasks: [pick-place, recovery]
    weights:
      uri: hf://IffYuan/Embodied-R1.5@c6765aae9ff10325b1764d45b8682e6cccaacad8
      sha256: 85fde5c8f31eeb2cb6e71f78827dc1a5d290c4b3b034d95311b0ed517ff695b5
      license: Apache-2.0 (model card); IffYuan/Embodied-R1-3B-v1@4dfe26d16f26989a9c4595f22a5a5e5bb502ab0d with GAP_EMBODIED_R1_MODEL (model card license "other"; code Apache-2.0)
    provenance:
      authors: [Yifu Yuan, Haiqin Cui, Yaoting Huang, Jianye Hao]
      code: https://github.com/pickxiguapi/Embodied-R1/tree/41c4f683db87
      upstream_license: Apache-2.0
      paper: https://arxiv.org/abs/2508.13998
gap:
  requires: {gpu: true, weights: true}
  serving:
    command: ["python", "-m", "gap_core.rpc.server", "--bundle", "embodied-r1"]
    protocol: stdio-msgpack
    requires_gpu: true
  tools:
    - embodied-r1.point: Point at objects (REG), affordance regions (OFG), place targets (RRG) or an 8-point trace (VTG); frame pixels.
    - embodied-r1.query: Free-form question about a frame; returns the <answer> body.
    - embodied-r1.query_yes_no: Yes/no question about a frame (did the step succeed?); a bool.
---

# embodied-r1

[Embodied-R1](https://github.com/pickxiguapi/Embodied-R1) is a Qwen2.5-VL-3B
trained with RL to point for manipulation; [Embodied-R1.5](https://huggingface.co/IffYuan/Embodied-R1.5)
(Qwen3-VL-8B) adds task planning, process detection, error localisation and
correction, and runs them as a Planner-Grounder-Corrector loop. Both are
served here through transformers (`AutoModelForImageTextToText`), weights
pinned by commit. Image in: RGB uint8 `[H, W, 3]`; points out in frame pixels.

```python
rgb = ctx.tool("robot.get_observation")["cameras"][0]["rgb"]
p = ctx.tool("embodied-r1.point", image=rgb, instruction="the handle of the mug", mode="OFG")
t = ctx.tool(
    "embodied-r1.point", image=rgb, instruction="put the red brick on the plate", mode="RRG"
)
ok = ctx.tool("embodied-r1.query_yes_no", image=rgb, prompt="Is the red brick on the plate?")[
    "answer"
]
```

## Tools

| call | gives |
| --- | --- |
| `embodied-r1.point(image, instruction, mode="REG", label="")` | `{pixel_x, pixel_y, found, points: [{pixel_x, pixel_y, label}], answer}` (gemini-er.point's shape plus the raw reply) |
| `embodied-r1.query(image, prompt, think=True)` | `{text, raw}`: `text` is the `<answer>` body |
| `embodied-r1.query_yes_no(image, prompt)` | `{answer, text, raw}`; `answer` False when the reply is neither yes nor no |

- Prompts for `point` are upstream's `CONF_MODE` templates
  (`inference_example.py`), which ask for a `<think>` block and then the
  points; generation is greedy, 1024 new tokens, `max_pixels` 3.2 MP
  (upstream's eval settings).
- R1.5 answers `[{"point_2d": [x, y]}]` on a 0-1000 grid; R1-3B answers
  `<point>[[x, y]]</point>` in pixels of the image the processor resized
  (multiples of 28). Both are mapped back to the frame and clipped.

## Install

```bash
uv sync --project tools/embodied-r1
```

R1.5 is 4 safetensors shards (~17 GB, bf16 ~20 GB VRAM); R1-3B ~8 GB. Env:
`GAP_EMBODIED_R1_MODEL` (a pinned repo or a local directory),
`GAP_EMBODIED_R1_DEVICE` (default `cuda`).

## Measured

Real station frames, 2026-11-30, R1.5 on a GCP RTX PRO 6000 against
`gemini-er.point` (gemini-robotics-er-2-preview, run twice): 12 REG queries
on 3 frames (`g_sota_frames_20261103-1421/frame_01.png`, the first top and
left-wrist frames of `pens/runs/real-g4a`), a hit when the first point is
inside a hand-drawn box of the named part.

| pointer | hits / 12 | no answer | s / call |
| --- | --- | --- | --- |
| embodied-r1.point (R1.5) | 9 | 2 (laptop, black pen: empty `<answer>`) | 1.6 median (after a ~60 s load) |
| gemini-er.point, run 1 / run 2 | 8 / 9 | 4 / 3 (different queries each run) | 2.7 / 2.6 |

Every point either model gave was on the named part except one: R1.5
pointed at the red cap for "the orange pen cap" (a look-alike two caps
away). Large parts (pegboard, grippers, metal plate, pen holder) were hits
for both. R1.5 answered the pen caps (yellow, red) gemini-er often returned
nothing for; gemini-er found the laptop and the black pen R1.5 left empty.

R1.5 writes `<point>[[x, y]]</point>` (not only `point_2d`) and both forms
are on the 0-1000 grid; the first version of the bundle read the `<point>`
form as R1-3B pixels and returned points clipped to the frame corner
(fixed, `test_r15_point_tag_reply_is_on_the_1000_grid`). `query` /
`query_yes_no` were not measured. CPU unit tests cover the parsing, the
coordinate mapping and the tool contract with the model faked
(`tests/bundles/test_embodied_r1.py`).

## Gotchas

- R1-3B's model card says license "other" (the code is Apache-2.0): check it
  before shipping that checkpoint.
- The `<think>` block makes a call slow (hundreds of tokens); `query(...,
  think=False)` skips the instruction to reason.
- A reply without parsable points gives `found: False`; `answer` holds what
  the model said.
