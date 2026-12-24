# SPDX-License-Identifier: Apache-2.0
"""Move a pinch on an upright object along the finger, so the object sits on the middle of the pads.

A pinch is usually aimed with the tool point, the end of the fingertips, on the object. On a
hand that leans, the pads then run away from the object on one side: it is held only if the hand
stands off toward its tips, and missed if it stands off toward its wrist. This script puts the
object's axis on the middle of the pad instead, as deep as the hand's body and the floor allow,
and says how far the hand may then stand off either way.
"""

import json
import math
from typing import TypedDict

from gap import NodeContext

PADS = (
    # metres behind the tool point along the finger (from, to), half width across the pad
    (-0.0022, 0.0117, 0.0078),
    (0.0117, 0.0155, 0.0137),
    (0.0155, 0.0633, 0.0190),
    (0.0633, 0.0772, 0.0340),
)
"""One finger of the YAM hand from its tip to its root, from the captured twin's collision boxes."""
BODY_M = PADS[-1][1]
"""Where the hand's body begins behind the tool point. Nothing between the fingers reaches further."""
WIDE_M = PADS[2][1]
"""Where the finger's wide, even part ends. The seat puts the object's top CLEAR_M before it."""
SEAT_M = 0.039
"""The middle of that wide part, behind the tool point."""
CLEAR_M = 0.005
EDGE_M = 0.002
HOLD_M = 0.008
"""A round shaft was held when at least HOLD_M of its length lay further than EDGE_M inside a pad.

Fitted to three scans of the hand's offset in the captured twin (2026-12-22, a 16 mm marker 120 mm
tall, 15 N a finger): tool point on the axis with the hand leaning 34 and 11 degrees, and the 34
degree hand 10 mm higher. The fit is within one 5 mm cell of each. For the seated pose it gives
25 mm toward the wrist and 33 mm toward the tips. The scan of 2026-12-23 held from 25 mm toward
the wrist to 40 mm toward the tips, and lost two of those fourteen cells in the lift.
"""
LOWEST_M = 0.004
"""Lowest tool height over the support that is asked for."""
SPARE_M = 0.008
"""How much further from the arm's shoulder a pose is also asked for. A station that accepts a pose
the arm meets within some millimetres does not say how far off it stays."""
REACH_M = 0.05
"""No offset further than this is looked at."""
LONGER_M = 0.010
"""A seat that lets the hand stand off no further still counts when this much more of the object
lies on the pads. A marker held by its top 23 mm slipped during the carry in 8 of 8 trials in the
twin. Seated along 52 mm, 7 of 8 were carried and let go in place and one was lost in the lift
(2026-12-23, the station's arrival, 15 N a finger)."""


class Output(TypedDict):
    route: str
    grasp_point: dict
    seat_m: float
    toward_wrist_m: float
    toward_tips_m: float
    contact_m: float
    given_json: str
    reason: str


def _on_pad(along, across, pads, edge):
    return any(low <= along <= high and abs(across) <= half - edge for low, high, half in pads)


def contact(out, tool_z, lean, low_z, top_z, pads=PADS, edge=EDGE_M, step=0.001):
    """Length of an upright shaft from ``low_z`` to ``top_z`` that lies on the pads.

    ``out`` is how far the tool point stands beyond the shaft's axis the way the fingertips
    point, ``tool_z`` its height and ``lean`` the finger's angle from straight down, in radians.
    """
    sin, cos = math.sin(lean), math.cos(lean)
    count = max(1, round((top_z - low_z) / step))
    on = 0
    for index in range(count):
        up = low_z + (index + 0.5) * (top_z - low_z) / count - tool_z
        on += _on_pad(out * sin + up * cos, up * sin - out * cos, pads, edge)
    return on * (top_z - low_z) / count


def holds(out, tool_z, lean, low_z, top_z, pads=PADS, body=BODY_M, edge=EDGE_M, hold=HOLD_M):
    """Whether the pads would keep the shaft with the tool point there, by the fitted rule."""
    top_along = out * math.sin(lean) + (top_z - tool_z) * math.cos(lean)
    return top_along <= body and contact(out, tool_z, lean, low_z, top_z, pads, edge) >= hold


def tolerated(out, tool_z, lean, low_z, top_z, step=0.001, **shape):
    """(toward the wrist, toward the tips): how far the hand may stand off along its lean and hold."""
    if not holds(out, tool_z, lean, low_z, top_z, **shape):
        return 0.0, 0.0
    sides = []
    for sign in (-1, 1):
        far = 0.0
        while far < REACH_M and holds(out + sign * (far + step), tool_z, lean, low_z, top_z, **shape):
            far += step
        sides.append(round(far, 4))
    return sides[0], sides[1]


def seated(lean, low_z, top_z, seat, wide=WIDE_M, clear=CLEAR_M, lowest=LOWEST_M):
    """(out, tool_z) of the tool point that puts the shaft's axis ``seat`` behind it on the finger's middle.

    The object's top comes ``clear`` before the end of the finger's wide part. A tool point that
    would come under ``lowest`` above ``low_z`` is raised.
    """
    sin, cos = math.sin(lean), math.cos(lean)
    crossing = top_z - max(0.0, wide - clear - seat) / cos
    tool_z = max(crossing - seat * cos, low_z + lowest)
    # At this height the axis crosses the finger's middle ``out / sin`` behind the tool point.
    return seat * sin, tool_z


def run(
    ctx: NodeContext,
    grasp_point: dict,
    close_heading_deg: float,
    top_z: float,
    tilt_deg: float = 0.0,
    support_z: float = 0.0,
    object_position: dict | None = None,
    hand_offset: dict | None = None,
    width_m: float = 0.0,
    seat_m: float = SEAT_M,
    spare_m: float = SPARE_M,
    lowest_m: float = LOWEST_M,
) -> Output:
    """Return the tool point that seats an upright object on the pads of this pinch.

    ``grasp_point`` is the tool point a pinch was chosen with, ``close_heading_deg`` and
    ``tilt_deg`` its closing heading and lean as ``robot.grasp_frame`` takes them. The object
    stands from ``support_z`` to ``top_z`` on the axis through ``object_position``, or through
    ``grasp_point`` when that is left out. ``hand_offset`` is where the hand really is, seen from
    where the arm reports it, as the grasp will subtract it from what it sends. ``width_m`` is
    the object's width where it is pinched. Wider than a pad, it does not lie along one and the
    given point is returned.

    The seated point is taken when the hand may then stand off further, on its worse side, than
    with the given one, or as far with ``LONGER_M`` more of the object on the pads, and the arm
    reports a path to it and to a point ``spare_m`` further from its shoulder. A shallower seat
    is tried when it does not. Otherwise the given point is returned.
    """
    frame = ctx.tool("robot.grasp_frame", close_heading_deg=close_heading_deg, tilt_deg=tilt_deg)
    approach = frame.get("approach")
    if not approach:
        # As robot.grasp_frame leans the hand: about the closing axis, from straight down.
        yaw, tilt = math.radians(close_heading_deg), math.radians(tilt_deg)
        approach = {
            "x": -math.sin(yaw) * math.sin(tilt),
            "y": math.cos(yaw) * math.sin(tilt),
            "z": -math.cos(tilt),
        }
    flat = math.hypot(approach["x"], approach["y"])
    lean = math.atan2(flat, -approach["z"])
    tips = (approach["x"] / flat, approach["y"] / flat) if flat > 1e-6 else (0.0, 0.0)
    axis = object_position or grasp_point
    low_z, top_z = float(support_z), float(top_z)
    given_out = (grasp_point["x"] - axis["x"]) * tips[0] + (grasp_point["y"] - axis["y"]) * tips[1]
    given = tolerated(given_out, grasp_point["z"], lean, low_z, top_z)
    given_contact = contact(given_out, grasp_point["z"], lean, low_z, top_z)
    said = {
        "toward_wrist_m": given[0],
        "toward_tips_m": given[1],
        "contact_m": round(given_contact, 4),
    }

    def answer(route, point, seat, window, length, reason):
        return {
            "route": route,
            "grasp_point": point,
            "seat_m": seat,
            "toward_wrist_m": window[0],
            "toward_tips_m": window[1],
            "contact_m": round(length, 4),
            "given_json": json.dumps(said),
            "reason": reason,
        }

    known = hand_offset or {}
    shoulder = frame.get("shoulder")
    if width_m > 2 * PADS[2][2]:
        return answer("as_given", dict(grasp_point), 0.0, given, given_contact, "the object is wider than a pad")
    reason = "the given point already holds the object as far off as a seated one"
    for share in (1.0, 2 / 3, 1 / 3):
        seat = share * seat_m
        out, tool_z = seated(lean, low_z, top_z, seat, lowest=lowest_m)
        window = tolerated(out, tool_z, lean, low_z, top_z)
        more = contact(out, tool_z, lean, low_z, top_z) - given_contact
        if min(window) < min(given) or (min(window) == min(given) and more < LONGER_M):
            continue
        point = {"x": axis["x"] + out * tips[0], "y": axis["y"] + out * tips[1], "z": tool_z}
        sent = {k: point[k] - float(known.get(k, 0.0)) for k in "xyz"}
        poses = [{"position": sent, "rotation": frame["rotation"]}]
        if shoulder and spare_m:
            dx, dy = sent["x"] - shoulder["x"], sent["y"] - shoulder["y"]
            grow = 1 + spare_m / max(math.hypot(dx, dy), spare_m)
            further = {**sent, "x": shoulder["x"] + grow * dx, "y": shoulder["y"] + grow * dy}
            poses.append({"position": further, "rotation": frame["rotation"]})
        reply = ctx.tool("robot.check_motion_path", poses=poses)
        if reply.get("reachable"):
            length = contact(out, tool_z, lean, low_z, top_z)
            return answer("seated", point, round(seat, 4), window, length, "")
        reason = reply.get("reason") or "the arm reports no path to a seated point"
    return answer("as_given", dict(grasp_point), 0.0, given, given_contact, reason)
