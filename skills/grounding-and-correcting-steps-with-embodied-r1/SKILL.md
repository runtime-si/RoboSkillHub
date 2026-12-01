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

Live: **pending: no GPU host** (the GCP pool could not be started, gcloud
reauthentication failed; AutoDL timed out). The planned check is R1.5
against `gemini-er.point` on the real station frames
(`g_sota_frames_20261103-1421`): points inside hand-labelled masks for the
affordance and place queries, and the success question on frames before and
after a placement.

## Limits

- One frame, no history: a step whose failure is not visible in the frame
  (a slipped grasp hidden by the hand) is judged on what is visible.
- Points are pixels; depth and a camera model are needed to act on them.
- R1.5 needs ~20 GB of GPU memory and seconds per call (it reasons in a
  `<think>` block first): use it after a step, not inside a servo loop.
