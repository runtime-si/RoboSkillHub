# SPDX-License-Identifier: Apache-2.0
"""The one place a pick-and-place loop keeps what it tried, between visits of its nodes."""

import json
import math
from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    route: str
    history_json: str
    tried: int
    seen_at: dict
    choose_exit: str
    grasp_exit: str
    place_exit: str
    grasp_point: dict
    hand_point: dict
    close_heading_deg: float
    tilt_deg: float
    preshape: float
    opening_m: float
    closed_opening: float
    hand_offset: dict
    still: int
    was_put: bool
    looks_json: str
    outcome: str
    subject_was: str


def _learned(offset, point, hand, heading_deg, before, now, reach_m):
    """``offset`` corrected along the closing axis by where the closing left the object.

    Jaws that close on an object centre it between them. ``point`` was the middle of the pinch
    on the object as it lay ``before``. Moved along with the object to ``now``, it says where the
    jaws really were, against where the arm thought them.
    """
    if not all((point, hand, before, now)):
        return offset
    if math.dist([before[k] for k in "xy"], [now[k] for k in "xy"]) > reach_m:
        return offset
    axis = {"x": math.cos(math.radians(heading_deg)), "y": math.sin(math.radians(heading_deg))}
    off = sum((point[k] + now[k] - before[k] - hand[k]) * axis[k] for k in "xy")
    if abs(off) > reach_m:
        return offset
    return {**offset, **{k: offset[k] + off * axis[k] for k in "xy"}}


def run(
    ctx: NodeContext,
    attempts: int,
    history_json: str = "[]",
    tried: int = -1,
    object_position: dict | None = None,
    seen_at: dict | None = None,
    choose_exit: str = "",
    grasp_exit: str = "",
    place_exit: str = "",
    grasp_point: dict | None = None,
    hand_point: dict | None = None,
    close_heading_deg: float = 0.0,
    tilt_deg: float = 0.0,
    preshape: float = 1.0,
    opening_m: float = -1.0,
    closed_opening: float = -1.0,
    hand_offset: dict | None = None,
    touched_from: float = 0.03,
    reach_m: float = 0.02,
    subject: str = "",
    subject_was: str = "",
    start_offset: dict | None = None,
) -> Output:
    """Add the last attempt to the history and say whether another one is left.

    A node's output stays readable after a loop returns to it, so ``place_exit``
    can be from an earlier attempt. It counts only if the last grasp held, and
    ``grasp_exit`` only if the last choice led to a grasp.

    ``hand_offset`` is where the hand really is, seen from where the arm reports it. It starts
    from what the caller knows and is corrected after every closing that touched the object and
    let go of it again near by.

    ``subject`` names what the loop is working on, and ``subject_was`` what the history given
    here belongs to. When a graph moves several objects one after another and the two differ,
    the history, the count and the corrected offset start again, the offset from ``start_offset``.
    """
    history = json.loads(history_json)
    outcome = choose_exit
    offset = hand_offset or {"x": 0.0, "y": 0.0, "z": 0.0}
    if subject_was and subject != subject_was:
        history, tried, seen_at = [], 0, None
        offset = start_offset or {"x": 0.0, "y": 0.0, "z": 0.0}
    if choose_exit == "selected":
        outcome = grasp_exit
        if grasp_exit == "possible_hold":
            outcome = place_exit
        history.append(
            {
                "grasp_point": grasp_point,
                "hand_point": hand_point or None,
                "close_heading_deg": close_heading_deg,
                "tilt_deg": tilt_deg,
                "preshape": preshape,
                "outcome": outcome,
                "opening_m": opening_m,
                "object_position": seen_at or {},
            }
        )
        if outcome in ("slipped", "unverified") and closed_opening > touched_from:
            offset = _learned(
                offset,
                grasp_point,
                hand_point,
                close_heading_deg,
                seen_at,
                object_position,
                reach_m,
            )
    tried += 1
    return {
        "route": "again" if tried <= attempts else "spent",
        "history_json": json.dumps(history),
        "tried": tried,
        "seen_at": object_position or {},
        "choose_exit": "",
        "grasp_exit": "",
        "place_exit": "",
        "grasp_point": {},
        "hand_point": {},
        "close_heading_deg": 0.0,
        "tilt_deg": 0.0,
        "preshape": 1.0,
        "opening_m": -1.0,
        "closed_opening": -1.0,
        "hand_offset": offset,
        "still": 0,
        "was_put": False,
        "looks_json": "[]",
        "outcome": outcome,
        "subject_was": subject,
    }
