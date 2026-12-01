# Adapted from TidyBot (https://github.com/jimmyyhwu/tidybot) @ c060278de506,
# robot/controller.py Controller.place_object and server/teleop.py's 'drop'
# primitive (place_object at place_height 0.3), MIT License, Copyright (c) 2023 Jimmy Wu.
# Changes: robot.* connector tools in place of the Kinova IK and joint moves; the
# release height is the bin rim plus a safety margin under the held object's
# lowest point instead of a fixed 0.3 m; a carry at cruise height first; a
# normal place on the bin floor when the opening is too small for a drop; the
# landing checked with a locate tool (the overhead camera).
"""Carry a held object over a bin at cruise height, lower it until its lowest point is a margin above the rim, release, and check it landed inside."""

from __future__ import annotations

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

logger = logging.getLogger(__name__)

CRUISE_ABOVE_RIM = 0.06
"""Height of the object's lowest point over the rim during the carry [m]. At 0.12 the YAM twin's left
arm stopped ~1 cm short over a bin 30 cm in front of it (servo timeout); 0.06 reached every time."""

DROP_MARGIN = 0.03
"""Gap between the object's lowest point and the rim at release [m]; TidyBot drops from 0.3 m."""

LATERAL_MARGIN = 0.015
"""Room the object needs on each side inside the opening for a drop [m]: release
position error plus the object's sway. Under this the skill places instead."""

PLACE_ABOVE_FLOOR = 0.005
"""Gap between the object's lowest point and the bin floor for the fallback place [m]."""

ARRIVE_TOL = 0.012
"""A move the connector reports as not reached still counts when the tool centre reads back within this
of the target [m]: the real YAM station's per-move tolerance. The twin's servo reported ``timeout`` with
the hand within 1 mm of the pose over the bin."""

DROPPED_MARGIN = 0.003
"""A jaw gap within this of the closed stop means the object is already gone [m]."""


class Output(TypedDict):
    route: str
    detail: str
    mode: str
    release_height_m: float
    landed_position: list[float]


def _xyz(v: Any) -> np.ndarray:
    if isinstance(v, dict):
        v = v.get("pose", v)
        v = v.get("position", v.get("center", v))
    if isinstance(v, dict):
        return np.array([float(v["x"]), float(v["y"]), float(v["z"])])
    return np.asarray(v, dtype=float)[:3]


def _located(reply: Any) -> np.ndarray | None:
    if not isinstance(reply, dict):
        return None
    for src in (reply, reply.get("obb") or {}, reply.get("pose") or {}):
        for key in ("position", "center"):
            if src.get(key) is not None:
                return _xyz({"position": src[key]})
    return None


def _refusal(reply: Any) -> str:
    if not isinstance(reply, dict):
        return ""
    if reply.get("outcome") not in (None, "reached"):
        return f"{reply['outcome']}: {reply.get('reason', '')}".rstrip(": ")
    if reply.get("reached") is False or reply.get("success") is False:
        return str(reply.get("reason") or "the move reported failure")
    return ""


def run(
    ctx: NodeContext,
    rim_center: list[float],
    opening_half_extents: list[float],
    object_half_extents: list[float],
    bottom_below_tool_m: float,
    bin_floor_z: float | None = None,
    locate_tool: str = "",
    locate_args: dict[str, Any] | None = None,
    cruise_above_rim_m: float = CRUISE_ABOVE_RIM,
    drop_margin_m: float = DROP_MARGIN,
    lateral_margin_m: float = LATERAL_MARGIN,
    arm_id: int = 0,
) -> Output:
    arm = {"arm_id": int(arm_id)} if arm_id else {}
    rim = np.asarray(rim_center, dtype=float)
    half = np.asarray(opening_half_extents, dtype=float)[:2]
    obj = np.asarray(object_half_extents, dtype=float)
    out: Output = {
        "route": "unreachable",
        "detail": "",
        "mode": "",
        "release_height_m": 0.0,
        "landed_position": [],
    }

    def held() -> bool:
        try:
            fit = (ctx.tool("robot.describe_gripper", **arm) or {}).get("width_fit") or {}
            frac = float((ctx.tool("robot.get_gripper", **arm) or {}).get("position", 1.0))
        except Exception:
            return True
        at_open, at_closed = (
            float(fit.get("at_open_m") or 0.0),
            float(fit.get("at_closed_m") or 0.0),
        )
        width = at_closed + frac * (at_open - at_closed) if at_open > at_closed else frac
        return width > at_closed + DROPPED_MARGIN

    ee = ctx.tool("robot.get_ee_pose", **arm)
    ee = ee.get("pose", ee)
    rotation = ee["rotation"]

    def move(p: dict[str, float]) -> str:
        why = _refusal(
            ctx.tool(
                "robot.go_to_pose_cartesian", pose={"position": p, "rotation": rotation}, **arm
            )
        )
        if not why:
            return ""
        now = _xyz(ctx.tool("robot.get_ee_pose", **arm))
        if float(np.linalg.norm(now - _xyz(p))) <= ARRIVE_TOL:
            return ""
        return why

    def go(z_bottom: float) -> str:
        return move(
            {"x": float(rim[0]), "y": float(rim[1]), "z": float(z_bottom + bottom_below_tool_m)}
        )

    if not held():
        out.update(
            route="dropped_early", detail="the jaws were on the closed stop before the carry"
        )
        return out
    footprint = float(np.max(obj[:2]))
    room = float(np.min(half)) - footprint
    mode = "drop" if room >= lateral_margin_m else "place"
    if mode == "place" and bin_floor_z is None:
        out.update(
            route="unreachable",
            mode=mode,
            detail=f"{room * 1e3:.0f} mm of room each side is under {lateral_margin_m * 1e3:.0f} mm and no bin_floor_z to place on",
        )
        return out
    out["mode"] = mode
    cruise = float(rim[2] + cruise_above_rim_m)
    here = _xyz(ee)
    lift = {
        "x": float(here[0]),
        "y": float(here[1]),
        "z": max(float(here[2]), cruise + bottom_below_tool_m),
    }
    if why := move(lift):
        out["detail"] = f"lift to cruise: {why}"
        return out
    if why := go(cruise):
        out["detail"] = f"carry over the bin: {why}"
        return out
    if not held():
        out.update(route="dropped_early", detail="lost during the carry")
        return out
    release = (
        float(rim[2] + drop_margin_m) if mode == "drop" else float(bin_floor_z + PLACE_ABOVE_FLOOR)
    )
    if why := go(release):
        out["detail"] = f"descent to release: {why}"
        return out
    out["release_height_m"] = round(
        release - (float(rim[2]) if mode == "drop" else float(bin_floor_z)), 4
    )
    ctx.tool("robot.open_gripper", **arm)
    go(cruise)
    if not locate_tool:
        out.update(
            route="released", detail=f"{mode}: released, no locate_tool to check the landing"
        )
        return out
    try:
        found = _located(ctx.tool(locate_tool, **(locate_args or {})))
    except Exception as exc:
        logger.info("drop: %s failed (%s)", locate_tool, exc)
        found = None
    if found is None:
        out.update(route="missed", detail=f"{mode}: the object was not seen after the release")
        return out
    out["landed_position"] = [round(float(v), 4) for v in found]
    off = np.abs(found[:2] - rim[:2])
    inside = bool(np.all(off <= half) and found[2] < rim[2])
    out.update(
        route="landed" if inside else "missed",
        detail=f"{mode}: rests {np.round(off * 1e3).tolist()} mm off the opening centre (half {np.round(half * 1e3).tolist()} mm), "
        f"z {found[2]:.3f} vs rim {rim[2]:.3f}",
    )
    return out
