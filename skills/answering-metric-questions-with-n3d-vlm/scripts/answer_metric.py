"""Answer one metric question about seen objects (size, distance, which is closer, 3D box) with N3D-VLM."""

from __future__ import annotations

import re
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

KINDS = ("size", "distance", "camera_distance", "closer", "box")

_STOP = {"the", "a", "an", "of", "with", "on", "in", "to", "and", "is", "lying"}


class Output(TypedDict):
    route: str
    kind: str
    question: str
    answer: str
    value_m: float | None
    closer: str
    box: dict[str, Any] | None
    box_center_m: list[float] | None
    box_size_m: list[float] | None
    boxes: list[dict[str, Any]]
    evidence: str


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP}


def question_for(kind: str, obj: str, other: str = "", dimension: str = "size") -> str:
    """The question N3D-VLM is asked for *kind* (its spatial-reasoning phrasing)."""
    if kind == "size":
        return f"What is the {dimension} of the {obj} in millimeters?"
    if kind == "distance":
        return f"What is the distance between the {obj} and the {other}, in millimeters?"
    if kind == "camera_distance":
        return f"How far is the {obj} from the camera, in millimeters?"
    if kind == "closer":
        return f"Which is closer to the camera: the {obj} or the {other}?"
    if kind == "box":
        return f"Where is the {obj}?"
    raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")


def pick_named(text: str, obj: str, other: str) -> str:
    """Which of *obj* / *other* the answer says is closer ('' when it cannot tell).

    N3D-VLM answers "Which is closer: A or B?" as a yes/no about A ("Yes, it
    is in front of B." / "No, it is not."), so a leading yes/no decides;
    otherwise the object whose distinct words the answer names more.
    """
    lead = re.match(r"\s*(yes|no)\b", text or "", re.IGNORECASE)
    if lead:
        return obj if lead.group(1).lower() == "yes" else other
    said = _words(text)
    a, b = _words(obj) - _words(other), _words(other) - _words(obj)
    sa, sb = len(said & a), len(said & b)
    if sa == sb:
        return ""
    return obj if sa > sb else other


def best_box(boxes: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    """The grounded box whose label shares most words with *name* (None when none shares any)."""
    want = _words(name)
    scored = [(len(_words(b.get("label", "")) & want), i) for i, b in enumerate(boxes)]
    scored = [s for s in scored if s[0] > 0]
    if not scored:
        return None
    return boxes[max(scored)[1]]


def _camera(observation: dict[str, Any], name: str) -> dict[str, Any]:
    cams = observation["cameras"]
    for cam in cams:
        if cam.get("name") == name:
            return cam
    if len(cams) == 1:
        return cams[0]
    raise ValueError(f"no camera {name!r} in the observation ({[c.get('name') for c in cams]})")


def _length_m(text: str) -> float | None:
    m = re.search(
        r"(-?\d+(?:\.\d+)?)\s*(millimet(?:er|re)s?|mm|centimet(?:er|re)s?|cm|met(?:er|re)s?|m)\b",
        text or "",
        re.IGNORECASE,
    )
    if m:
        unit = m.group(2).lower()
        scale = 1e-3 if unit.startswith("milli") or unit == "mm" else 1e-2 if unit.startswith("centi") or unit == "cm" else 1.0
        return float(m.group(1)) * scale
    bare = re.search(r"-?\d+(?:\.\d+)?", text or "")
    return float(bare.group(0)) if bare else None


def run(
    ctx: NodeContext,
    kind: str,
    object_description: str,
    other_description: str = "",
    dimension: str = "size",
    question: str = "",
    observation: dict[str, Any] | None = None,
    camera_name: str = "wrist",
) -> Output:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    if kind in ("distance", "closer") and not other_description:
        raise ValueError(f"kind {kind!r} needs other_description")
    q = question or question_for(kind, object_description, other_description, dimension)
    if observation is None:
        observation = ctx.tool("robot.get_observation")
    cam = _camera(observation, camera_name)
    res = ctx.tool(
        "n3d-vlm.ask",
        image=cam["rgb"],
        depth=cam["depth"],
        intrinsics=cam["intrinsics"],
        questions=[q],
    )[0]
    answer, boxes = res["answer"].split("</think>")[-1].strip() or res["answer"], res["boxes"]
    box = best_box(boxes, object_description)
    other_box = best_box(boxes, other_description) if other_description else None
    out: Output = {
        "route": "answered",
        "kind": kind,
        "question": q,
        "answer": answer,
        "value_m": None,
        "closer": "",
        "box": box,
        "box_center_m": box["center_m"] if box else None,
        "box_size_m": box["size_m"] if box else None,
        "boxes": boxes,
        "evidence": "",
    }
    if kind == "box":
        if box is None:
            out["route"] = "not_found"
            out["evidence"] = f"no grounded box matches {object_description!r} ({[b['label'] for b in boxes]})"
        else:
            out["evidence"] = f"box {box['label']!r} at {np.round(box['center_m'], 3).tolist()} m"
        return out
    if kind == "closer":
        named = pick_named(answer, object_description, other_description)
        if not named and box is not None and other_box is not None:
            named = object_description if box["center_m"][2] < other_box["center_m"][2] else other_description
            out["evidence"] = "answer named neither; decided by the grounded boxes' depth"
        if not named:
            out["route"] = "not_found"
            out["evidence"] = f"answer names neither object: {answer!r}"
        out["closer"] = named
        return out
    value = _length_m(answer)
    if value is None and kind == "distance" and box is not None and other_box is not None:
        value = float(np.linalg.norm(np.subtract(box["center_m"], other_box["center_m"])))
        out["evidence"] = "answer had no number; distance between the grounded box centres"
    if value is None and kind == "camera_distance" and box is not None:
        value = float(box["center_m"][2])
        out["evidence"] = "answer had no number; the grounded box centre's depth"
    if value is None:
        out["route"] = "not_found"
        out["evidence"] = f"no length in the answer: {answer!r}"
    out["value_m"] = value
    return out
