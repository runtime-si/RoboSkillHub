# After Embodied-R1.5's Planner-Grounder-Corrector loop (Yuan et al., 2026; huggingface.co/IffYuan/Embodied-R1.5,
# Apache-2.0) and Embodied-R1's pointing modes (github.com/pickxiguapi/Embodied-R1 at 41c4f683db87, Apache-2.0).
# Re-implemented on the hub's tools/embodied-r1 (no upstream code here): the corrector's three questions - did the
# step succeed, where did it go wrong, where should the hand go next - are one yes/no query and two pointing calls.
"""Check one executed step on a frame; when it failed, point at the failure and propose a correction point."""

from __future__ import annotations

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

logger = logging.getLogger(__name__)

SUCCESS_PROMPT = "The robot just tried this step: {step}. Did the step succeed?"
"""Asked through embodied-r1.query_yes_no; written for this skill, not upstream's (R1.5's process-detection
prompt is not published)."""

ERROR_PROMPT = "the place in the image that shows why this robot step failed: {step}"
"""OFG pointing query for the failure location (the misplaced part, the empty gripper, the gap)."""


class Result(TypedDict):
    route: str
    step_ok: bool
    error_point: list[float] | None
    correction_point: list[float] | None
    correction_points: list[list[float]]
    detail: str


def _frame(ctx: NodeContext, frame: Any, camera: str | int | None) -> np.ndarray | None:
    if frame is not None:
        return np.asarray(frame)
    obs = ctx.tool("robot.get_observation")
    cams = obs.get("cameras") or []
    for i, c in enumerate(cams):
        if camera is None or c.get("name") == camera or i == camera:
            if c.get("rgb") is not None:
                return np.asarray(c["rgb"])
    return None


def _first(res: dict[str, Any]) -> list[float] | None:
    pts = res.get("points") or []
    if not res.get("found") or not pts:
        return None
    return [float(pts[0]["pixel_x"]), float(pts[0]["pixel_y"])]


def run(
    ctx: NodeContext,
    step: str,
    goal: str | None = None,
    frame: Any = None,
    camera: str | int | None = None,
    assume_failed: bool = False,
    correction_mode: str = "RRG",
) -> Result:
    """``step`` is what the robot tried ("put the red brick on the blue plate"); ``goal`` the instruction the
    correction should serve (default ``step``). ``assume_failed`` skips the success question (another check
    already said it failed). ``correction_mode``: ``RRG`` (where the object should go) or ``OFG`` (the part to
    grasp / touch next)."""
    rgb = _frame(ctx, frame, camera)
    if rgb is None:
        return {
            "route": "unresolved",
            "step_ok": False,
            "error_point": None,
            "correction_point": None,
            "correction_points": [],
            "detail": "no RGB frame",
        }
    goal = goal or step
    if not assume_failed:
        yn = ctx.tool(
            "embodied-r1.query_yes_no", image=rgb, prompt=SUCCESS_PROMPT.format(step=step)
        )
        if yn.get("answer"):
            return {
                "route": "step_ok",
                "step_ok": True,
                "error_point": None,
                "correction_point": None,
                "correction_points": [],
                "detail": f"model says the step succeeded: {yn.get('text', '')[:200]}",
            }
    err = _first(
        ctx.tool(
            "embodied-r1.point", image=rgb, instruction=ERROR_PROMPT.format(step=step), mode="OFG"
        )
    )
    corr_res = ctx.tool("embodied-r1.point", image=rgb, instruction=goal, mode=correction_mode)
    corr = _first(corr_res)
    corr_all = [[float(p["pixel_x"]), float(p["pixel_y"])] for p in (corr_res.get("points") or [])]
    if corr is not None:
        route, detail = (
            "correction_point",
            f"correction point {corr} ({correction_mode}), failure at {err}",
        )
    elif err is not None:
        route, detail = "error_localized", f"failure at {err}; no correction point parsed"
    else:
        route, detail = (
            "unresolved",
            "step judged failed but no point parsed for the failure or the correction",
        )
    logger.info("grounding-and-correcting-steps: %s", detail)
    return {
        "route": route,
        "step_ok": False,
        "error_point": err,
        "correction_point": corr,
        "correction_points": corr_all,
        "detail": detail,
    }
