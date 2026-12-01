---
name: grounding-and-correcting-steps-with-embodied-r1
description: Checks one executed step on a camera frame with Embodied-R1.5
  (tools/embodied-r1) and, when it failed, points at where it went wrong and
  proposes a correction point - where the object should go (RRG) or what to
  act on next (OFG) - after R1.5's Planner-Grounder-Corrector loop. Use after
  a pick, place or insert whose outcome is uncertain, when the recovery needs
  a pixel target (to lift to 3D with depth) rather than only a failure label.
license: Apache-2.0
compatibility: requires gap>=0.1
metadata:
  category: recovery
  tags: [recovery, verify, pointing, vlm, embodied-r1]
  hub:
    stage: recover
    embodiments: [any]
    version: 0.1.0
    tasks: [pick-place, recovery]
    provenance:
      authors: [runtime-si]
      code: https://github.com/pickxiguapi/Embodied-R1/tree/41c4f683db87
      upstream_license: Apache-2.0
      paper: https://arxiv.org/abs/2508.13998
gap:
  allowed_tools:
    - robot.get_observation
    - embodied-r1.query_yes_no
    - embodied-r1.point
  required_inputs:
    step: string
  produces_outputs:
    step_ok: bool
    detail: string
  exit_conditions:
    step_ok: The model judged the step done on this frame; nothing else was asked.
    correction_point: The step was judged failed (or assume_failed) and the model gave a correction point in frame pixels (correction_point; error_point too when it located the failure).
    error_localized: The step was judged failed and the failure was located (error_point) but no correction point parsed.
    unresolved: No RGB frame, or the step was judged failed and neither point parsed.
  canonical_scripts:
    - check: scripts/check_and_correct.py
  examples:
    - title: Check a placement on the overhead camera and get a corrective place point
      path: examples/canonical_subgraph.json
---

# grounding-and-correcting-steps-with-embodied-r1

The hub has failure classifiers (classifying-failure-type-vlm, detecting
subtask success) and pointers (gemini-er, molmo), but no step that both says
"it failed, here" and "go there instead". Embodied-R1.5 is trained for both
(process detection, error localisation, correction; pointing on a 0-1000
grid), so one local model answers all three questions.

## How it composes

- **Before it**: the step that just ran, in words (`step`), and a frame
  (`frame`, or `camera` in `robot.get_observation`). `assume_failed: true`
  when a cheaper check already said it failed.
- **After it**: `correction_point` (and `correction_points`, R1.5 may give
  several) in frame pixels: lift it with depth (`depth.*`, the camera's
  intrinsics) to a place or grasp target and retry; `error_point` for a
  log, a re-grasp near the dropped part, or a VLM's second look.

## What it does

1. `embodied-r1.query_yes_no`: "The robot just tried this step: ... Did the
   step succeed?" Yes -> `step_ok`.
2. `embodied-r1.point` in OFG mode at "the place in the image that shows why
   this robot step failed: ..." -> `error_point`.
3. `embodied-r1.point` with `goal` (default `step`) in `correction_mode`
   (RRG: where the object should end up; OFG: the part to act on) ->
   `correction_point`.

The prompts of steps 1 and 2 were written for this skill (R1.5's own
process-detection and error-localisation prompts are not published); step 3
is upstream's RRG / OFG template (in tools/embodied-r1).

## Inputs

`step` (required), `goal`, `frame` | `camera`, `assume_failed` (false),
`correction_mode` (`RRG`).

## Outputs

`step_ok`, `error_point` `[x, y]` | null, `correction_point` `[x, y]` |
null, `correction_points`, `detail`.

## Checks

CPU unit tests with FakeContext (`tests/bundles/test_embodied_r1.py`): every
exit, the frame from the camera, `assume_failed`, and the tool's parsing.

Live (2026-11-30, the pointing half only; numbers in tools/embodied-r1):
on 12 object queries over 3 real station frames, `embodied-r1.point` (R1.5)
put its first point on the named part 9 times, `gemini-er.point` 8 and 9
times in two runs. R1.5 left 2 queries empty and once pointed at a
look-alike cap; it took 1.6 s a call on an RTX PRO 6000. The run found that
R1.5's `<point>[[x, y]]</point>` replies were mapped as pixels (points
clipped to the frame corner), fixed in the tool. Not yet measured: the
success question (`query_yes_no`) on frames before and after a step, and
the OFG / RRG correction points.

## Limits

- One frame, no history: a step whose failure is not visible in the frame
  (a slipped grasp hidden by the hand) is judged on what is visible.
- Points are pixels; depth and a camera model are needed to act on them.
- R1.5 needs ~20 GB of GPU memory and seconds per call (it reasons in a
  `<think>` block first): use it after a step, not inside a servo loop.
