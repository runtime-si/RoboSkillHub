"""Find every part like a few exemplar boxes (and unlike a few negative boxes) with SAM 3's visual-exemplar prompts."""

from __future__ import annotations

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext


class Output(TypedDict):
    route: str
    boxes: list[list[float]]
    scores: list[float]
    masks: list[Any]
    count: int
    reason: str


def _rgb(obs: dict[str, Any], camera: str) -> np.ndarray | None:
    cams = obs.get("cameras") or []
    if isinstance(cams, dict):
        cams = [{"name": k, **v} for k, v in cams.items()]
    for c in cams:
        if (not camera or str(c.get("name")) == camera) and c.get("rgb") is not None:
            return np.ascontiguousarray(np.asarray(c["rgb"])[..., :3]).astype(np.uint8)
    return None


def _xyxy(b: Any) -> list[float]:
    if isinstance(b, dict):
        return [float(b[k]) for k in ("x1", "y1", "x2", "y2")]
    return [float(v) for v in b]


def run(
    ctx: NodeContext,
    exemplar_boxes: list[list[float]],
    negative_boxes: list[list[float]] | None = None,
    text: str = "",
    camera: str = "",
    observation: dict[str, Any] | None = None,
    min_score: float = 0.5,
    min_count: int = 1,
    max_results: int = 100,
) -> Output:
    """``exemplar_boxes``: ``[x1, y1, x2, y2]`` boxes (pixels, ``camera``'s frame) around parts to find;
    ``negative_boxes``: parts that look close but must not be returned; ``text``: an optional noun phrase.
    ``min_score`` 0.5: see SKILL.md ("Measured") for recall and false boxes per floor."""
    ex = [_xyxy(b) for b in exemplar_boxes or []]
    if not ex:
        raise ValueError("detecting-parts-from-exemplars-sam3 needs at least one exemplar box")
    out: Output = {
        "route": "not_found",
        "boxes": [],
        "scores": [],
        "masks": [],
        "count": 0,
        "reason": "",
    }
    obs = observation if observation is not None else ctx.tool("robot.get_observation")
    img = _rgb(obs, camera)
    if img is None:
        out["reason"] = f"no RGB frame from {camera or 'any camera'}"
        return out
    try:
        r = ctx.tool(
            "sam3.detect_like",
            image=img,
            exemplar_boxes=ex,
            negative_boxes=[_xyxy(b) for b in negative_boxes or []],
            text=text,
            threshold=min_score,
            max_results=max_results,
        )
    except Exception as exc:  # noqa: BLE001
        out["reason"] = f"sam3.detect_like failed: {exc}"
        return out
    boxes = [_xyxy(b) for b in r.get("boxes") or []]
    out.update(
        boxes=boxes,
        scores=[float(s) for s in r.get("scores") or []],
        masks=list(r.get("masks") or []),
        count=len(boxes),
    )
    out["route"] = "found" if len(boxes) >= min_count else "not_found"
    out["reason"] = f"{len(boxes)} parts like the {len(ex)} exemplar(s) at score >= {min_score}"
    return out
