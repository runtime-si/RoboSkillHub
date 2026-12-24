# SPDX-License-Identifier: Apache-2.0
"""After a grasp whose jaws shut on nothing next to an object that never moved, offer the next hand offset to try."""

import json
import math
from typing import TypedDict

from gap import NodeContext

ORDERS = {
    "down_first": ((0, 1), (1, 0), (-1, 0), (0, 2), (1, 1), (-1, 1), (2, 0), (-2, 0)),
    "across_first": ((1, 0), (-1, 0), (2, 0), (0, 1), (1, 1), (-1, 1), (-2, 0), (0, 2)),
}
"""The named probe orders. A probe is steps across the closing axis and steps down.

Nothing along the closing axis: jaws that reach an object centre it, and the attempt history
learns that part.

``down_first``: on a real YAM station a hand sent near the table stood 6 to 8 mm high in seven runs of
2026-12-18 and 12-19. In the twin a hand 8 mm to the side of where it reports left a ring pick
at 7 of 8, and one also 10 mm higher took it to 0 of 8, five with the jaws shut on nothing
(2026-12-22, simulation).

``across_first``: for an approach that already arrives at the height it reports. In the twin an
upright marker was held with the hand anywhere from 0 to 30 mm to one side across the pads and
missed from 5 mm to the other (2026-12-22, simulation), and the station's camera put the hand 7 to
10 mm toward the arm's base there (2026-12-19).
"""

ORDER = ORDERS["down_first"]


def _order(order: str) -> tuple:
    """The probes of a named order, or of a JSON list of [steps across, steps down]."""
    if order in ORDERS:
        return ORDERS[order]
    try:
        probes = tuple((float(side), float(down)) for side, down in json.loads(order))
    except (TypeError, ValueError) as error:
        names = ", ".join(ORDERS)
        raise ValueError(f"order is one of {names}, or a JSON list of [across, down]: {order!r}") from error
    return probes


class Output(TypedDict):
    route: str
    hand_offset: dict
    search_json: str
    probe: int


def _touched(last: dict, now: dict | None, still_m: float) -> bool | None:
    """Whether the last attempt met the object: True, False, or None when the record cannot say."""
    outcome = last.get("outcome")
    if outcome in ("rejected", "unverified"):
        return None
    if outcome != "empty":
        return True
    before = last.get("object_position")
    if not before or not now:
        return None
    return math.dist([before[k] for k in "xy"], [now[k] for k in "xy"]) > still_m


def run(
    ctx: NodeContext,
    history_json: str,
    hand_offset: dict | None = None,
    object_position: dict | None = None,
    search_json: str = "{}",
    step_m: float = 0.01,
    still_m: float = 0.006,
    probes: int = 6,
    order: str = "down_first",
    toward: dict | None = None,
) -> Output:
    """Judge the last attempt of ``history_json`` and return the hand offset for the next one.

    ``history_json`` is the list ``remembering-grasp-attempts`` keeps: each attempt with its
    ``outcome``, ``grasp_point``, ``close_heading_deg`` and the ``object_position`` seen before
    it. ``object_position`` is where the object is seen now. ``hand_offset`` is the offset the
    last attempt used: where the hand really is, seen from where the arm reports it.

    An ``empty`` attempt whose object lies within ``still_m`` of where it lay shut clear of it.
    The offset then moves to the next probe of ``order``, in steps of ``step_m`` across the
    closing axis and down, starting from the offset in use when the search began. A probe whose
    grasp the station rejected is skipped. Any attempt that met the object ends the search on
    the offset it used.

    ``order`` is a name of ``ORDERS`` or a JSON list of ``[steps across, steps down]``.
    ``toward`` is the side the hand is thought to stand off to, seen from where it reports, as
    any horizontal vector: a station's reading of the hand, or the way from the object to the
    arm's base. With it a positive step across is on that side. Without it positive is a
    quarter turn left of the closing heading.
    """
    history = json.loads(history_json)
    state = {"judged": 0, "base": None, "probe": -1, **json.loads(search_json or "{}")}
    offset = {k: float((hand_offset or {}).get(k, 0.0)) for k in "xyz"}

    def said(route):
        return {
            "route": route,
            "hand_offset": offset,
            "search_json": json.dumps(state),
            "probe": state["probe"],
        }

    if len(history) <= state["judged"]:
        return said("unchanged")
    state["judged"] = len(history)
    last = history[-1]
    touched = _touched(last, object_position, still_m)
    searching = state["probe"] >= 0
    if touched or (touched is None and not (searching and last.get("outcome") == "rejected")):
        if touched:
            state.update(base=None, probe=-1)
        return said("measured" if touched else "unchanged")
    base = state["base"] if searching else offset
    heading = math.radians(float(last.get("close_heading_deg") or 0.0))
    across = (-math.sin(heading), math.cos(heading))
    if toward and across[0] * float(toward.get("x", 0.0)) + across[1] * float(toward.get("y", 0.0)) < 0:
        across = (-across[0], -across[1])
    tried = _order(order)
    index = state["probe"] + 1
    if index >= min(probes, len(tried)):
        state.update(base=None, probe=-1)
        offset = base
        return said("exhausted")
    side, down = tried[index]
    state.update(base=base, probe=index)
    offset = {
        "x": base["x"] + side * step_m * across[0],
        "y": base["y"] + side * step_m * across[1],
        "z": base["z"] + down * step_m,
    }
    return said("probe")
