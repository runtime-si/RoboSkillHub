# SPDX-License-Identifier: Apache-2.0
"""Compare where the cameras see an object with where the container's opening is."""

import json
import math
from typing import TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

FAR_SIDE = 0.35
"""How far off the middle a standing object is let go, as a share of the opening's half width."""


class Output(TypedDict):
    route: str
    object_position: dict
    offset_m: float
    inside_share: float
    hover_z: float
    lift_z: float
    travel_z: float
    bottom_z: float
    release_point: dict
    rest_z: float
    carry_point: dict
    neighbours_json: str
    put: bool
    looks_json: str
    reason: str


def _points(text: str) -> np.ndarray:
    rows = [[p[k] for k in "xyz"] if isinstance(p, dict) else p for p in json.loads(text or "[]")]
    return np.asarray(rows, dtype=float).reshape(-1, 3)


def _tallest(points, start, end, width) -> float:
    """Height of what stands within ``width`` of the straight way from ``start`` to ``end``.

    The third highest point, so that a stray depth pixel does not lift the whole path.
    """
    way = np.subtract(end, start)
    along = np.clip((points[:, :2] - start) @ way / max(way @ way, 1e-9), 0, 1)
    near = np.linalg.norm(points[:, :2] - start - along[:, None] * way, axis=1) < width
    return float(np.sort(points[near, 2])[-3]) if near.sum() >= 3 else -np.inf


def _without_hand(points, hand):
    """The points without the arm's own hand, which moves away with it: all that is near the
    tool in plan and not lower than its fingertips."""
    beside = np.hypot(points[:, 0] - hand["x"], points[:, 1] - hand["y"]) < 0.25
    return points[~(beside & (points[:, 2] > hand["z"] - 0.03))]


def _roomiest(centre, turn, half, radius, contents, floor):
    """Where in the opening a ball of ``radius`` comes to rest lowest, and the height of its underside.

    Of spots that differ by less than 1 cm it is the one nearest to the middle, so an empty
    container gives its middle.
    """
    room = 1 - min(radius + 0.01, half.min()) / half.min()
    steps = np.linspace(-1, 1, 15)
    unit = np.array([(0.0, 0.0), *((u, v) for u in steps for v in steps if math.hypot(u, v) <= 1)])
    local = np.column_stack([unit * room * half, np.zeros(len(unit))])
    spots = centre[:2] + turn.apply(local)[:, :2]
    rest, radius = np.full(len(spots), floor), max(radius, 0.02)  # points are up to 1 cm apart
    if len(contents) >= 3:
        away = np.linalg.norm(spots[:, None] - contents[None, :, :2], axis=2)
        under = np.sqrt(np.maximum(radius**2 - away**2, 0)) - radius
        touch = np.where(away < radius, contents[:, 2] + under, -np.inf)
        rest = np.maximum(rest, np.sort(touch, axis=1)[:, -3])
    off = np.linalg.norm(spots - centre[:2], axis=1)
    best = int(np.lexsort((off, rest > rest.min() + 0.01))[0])
    return spots[best], float(rest[best])


def _to_edge(spots, table):
    """How far each spot lies inside the convex outline ``table``, whose corners go round it."""
    table = np.asarray(table, dtype=float)
    side = np.roll(table, -1, axis=0) - table
    to = spots[:, None] - table[None]
    inward = side[None, :, 0] * to[..., 1] - side[None, :, 1] * to[..., 0]
    way = np.sign(
        np.sum(table[:, 0] * np.roll(table[:, 1], -1) - np.roll(table[:, 0], -1) * table[:, 1])
    )
    return (way * inward / np.linalg.norm(side, axis=1)).min(axis=1)


def _clear_spot(centre, reach, support_z, others, toward, need, table):
    """The point ``reach`` metres from the container with ``need`` metres of room around it that is
    nearest to ``toward``, or the one with the most room."""
    turns = np.radians(np.arange(0, 360, 15))
    spots = centre[:2] + reach * np.column_stack([np.cos(turns), np.sin(turns)])
    room = np.full(len(spots), need)
    if len(others):
        gaps = np.linalg.norm(spots[:, None] - others[None, :, :2], axis=2).min(axis=1)
        room = np.minimum(room, gaps)
    if len(table) >= 3:
        room = np.minimum(room, _to_edge(spots, table))
    near = np.linalg.norm(spots - [toward["x"], toward["y"]], axis=1)
    x, y = spots[int(np.lexsort((near, -room))[0])]
    return {"x": float(x), "y": float(y), "z": float(support_z)}


def run(
    ctx: NodeContext,
    target_obb: dict,
    points_json: str,
    top_z: float,
    support_z: float,
    container_obb: dict,
    opening_center: dict,
    rim_z: float,
    goal: str = "inside",
    obstacles_json: str = "[]",
    looks_json: str = "[]",
    grasp_exit: str = "",
    place_exit: str = "",
    container_points_json: str = "[]",
    contents_json: str = "[]",
    table_json: str = "[]",
    where: str = "",
    choose_exit: str = "",
    clearance_m: float = 0.03,
    finger_clearance_m: float = 0.02,
    beside_m: float = 0.08,
    was_put: bool = False,
    rest_m: float = 0.002,
    level_m: float = 0.0025,
    apart_m: float = 0.01,
    reach_in_m: float = 0.03,
    open_hand_m: float = 0.08,
    hold_steps: int = 0,
) -> Output:
    """Say whether the object is ``inside`` (or ``outside``) the container, and where it is now.

    The heights and the release point describe the next pick and place from the
    same measurement. They are filled in whenever both objects were seen. ``where`` is the
    locator's own answer: ``in`` or ``rim`` over the opening, ``beside`` or ``away`` outside. ``looks_json``
    is the same output of the look before: the object is at rest where any earlier look saw it.
    The exits of the last pick and place tell an object that was put down from one that fell to
    where it is. After ``choose_exit``
    ``none_reachable`` the release is over the middle and the crossing as low as the rim allows.
    Before it says ``placed`` the arm keeps still for ``hold_steps``.
    """
    out: Output = {
        "route": "unseen",
        "object_position": {},
        "offset_m": -1.0,
        "inside_share": -1.0,
        "hover_z": 0.0,
        "lift_z": 0.0,
        "travel_z": 0.0,
        "bottom_z": 0.0,
        "release_point": {},
        "rest_z": 0.0,
        "carry_point": {},
        "neighbours_json": "[]",
        "put": was_put,
        "looks_json": looks_json,
        "reason": "",
    }
    seen = _points(points_json)
    if not target_obb or not len(seen):
        return {**out, "reason": "no measured points on the object"}
    if not container_obb or not opening_center:
        return {**out, "reason": "no measured opening"}
    centre = np.array([opening_center[k] for k in "xyz"], dtype=float)
    half = np.array([container_obb["extent"][k] for k in "xy"], dtype=float)
    turn = Rotation.from_quat([container_obb["orientation"][k] for k in "wxyz"], scalar_first=True)

    def footprint(points):
        """Offsets from the opening's centre along the container's sides, 1 at its edge."""
        return np.abs(turn.inv().apply(points - centre)[:, :2] / half).max(axis=1)

    at = target_obb["center"]
    middle = np.array([[at[k] for k in "xyz"]], dtype=float)
    offset = float(np.hypot(*(middle[0, :2] - centre[:2])))
    spread = footprint(seen)
    share = float((spread <= 1).mean())
    hand = ctx.tool("robot.get_ee_pose")["pose"]["position"]
    others = _without_hand(_points(obstacles_json), hand)
    shell = _points(container_points_json)
    if len(shell):
        shell = shell[footprint(shell) < 1.1]
    contents = _without_hand(_points(contents_json), hand)
    if len(contents):
        other = cKDTree(seen).query(contents)[0] > 0.01
        contents = contents[other & (footprint(contents) < 1.1)]
    size = [float(target_obb["extent"][k]) for k in "xyz"]
    tall, long = size[2], max(size) > 2 * sorted(size)[1]
    out.update(
        object_position={k: float(at[k]) for k in "xyz"},
        offset_m=offset,
        inside_share=share,
        travel_z=float(rim_z) + finger_clearance_m,
        bottom_z=float(at["z"]) - tall,
        neighbours_json=json.dumps(others.round(4).tolist()),
    )
    over, plain = False, choose_exit == "none_reachable"
    if goal == "outside":
        length = float(np.ptp(seen[:, :2], axis=0).max())
        reach = float(half.max()) + length / 2 + 0.03
        shoulder = ctx.tool("robot.grasp_frame", close_heading_deg=0.0)["shoulder"]
        need = length / 2 + 0.02
        table = json.loads(table_json or "[]")
        spot = _clear_spot(centre, reach, support_z, others, shoulder, need, table)
        out["release_point"] = spot
        out["rest_z"] = float(support_z)
        if len(shell):
            # Pixels on the object's edge can pass for the container's.
            shell = shell[cKDTree(seen).query(shell)[0] > 0.01]
        if len(shell):
            # A few pixels of the container can carry the object's colour.
            gap = float(np.percentile(cKDTree(shell[:, :2]).query(seen[:, :2])[0], 5))
            done = float(footprint(middle)[0]) > 1 and gap > apart_m
        else:
            done = float(spread.min()) > 1.1
        done = where == "away" or (done and where in ("", "beside"))
    else:
        spot, out["rest_z"] = centre[:2], float(support_z)
        if not long and not plain:
            within = np.vstack([shell, contents])
            spot, out["rest_z"] = _roomiest(centre, turn, half, max(size), within, out["rest_z"])
        elif long and tall == max(size) and not plain:
            # The hand leans outward there, so the top of what stands leans back to the arm. Let go on
            # the far side it falls across the container, and over the middle against its wall.
            shoulder = ctx.tool("robot.grasp_frame", close_heading_deg=0.0)["shoulder"]
            way = centre[:2] - [shoulder["x"], shoulder["y"]]
            spot = centre[:2] + FAR_SIDE * half.min() * way / np.linalg.norm(way)
        central = math.hypot(*(spot - centre[:2])) + open_hand_m < half.min()
        down = float(rim_z) - (reach_in_m if central else 0)
        down = max(down, _tallest(contents, spot, spot, open_hand_m)) + 0.005
        out["release_point"] = {"x": float(spot[0]), "y": float(spot[1]), "z": down}
        if where:
            over, done = where in ("in", "rim"), where == "in"
        else:
            over = float(footprint(middle)[0]) <= 0.8 and share >= 0.5
            done = over and float(at["z"]) < float(rim_z)
    # The hand comes down over whatever stands next to the object, and lifts so that the object's
    # own lower half clears whatever stands between it and the place it goes to.
    goal_xy = np.array([out["release_point"][k] for k in "xy"])
    beside = _tallest(others, middle[0, :2], middle[0, :2], beside_m)
    way = others if plain else np.vstack([others, contents])
    # The fingers reach down beside a low object, but not beside a standing one held high.
    wide = max(size[:2]) + 0.025 if tall > 2 * max(size[:2]) else beside_m
    between = max(float(rim_z), _tallest(way, middle[0, :2], goal_xy, wide))
    out["hover_z"] = max(float(top_z), beside) + clearance_m
    out["lift_z"] = max(float(at["z"]) + 0.05, between + tall + finger_clearance_m)
    out["carry_point"] = {**out["release_point"], "z": out["lift_z"]}
    if goal != "outside" and long:
        # A long object drops in the way it hangs, and time in the air costs the hold. Others roll
        # or tip where they land, so the hand first goes down.
        out["release_point"] = out["carry_point"]
    # What creeps does not come back to where it was, and a look that was off by a few pixels does.
    here, looks = [round(float(at[k]), 5) for k in "xyz"], json.loads(looks_json)
    rests = any(
        math.dist(here[:2], was[:2]) < rest_m and abs(here[2] - was[2]) < level_m for was in looks
    )
    out["looks_json"] = json.dumps([*looks, here][-20:])
    # Jaws that closed on nothing left the object the way the attempt before did.
    if grasp_exit != "empty":
        out["put"] = not grasp_exit or (grasp_exit == "possible_hold" and place_exit == "released")
    if not done and not (over and looks and not rests):
        out["route"] = "not_placed"
    elif not rests:
        # Also on the rim or on the contents, from where it can still slide in.
        out["route"] = "moving"
    else:
        out["route"] = "placed" if out["put"] else "fell_in_place"
    out["reason"] = (
        f"the object's centre is {1000 * offset:.0f} mm from the opening's centre and "
        f"{100 * share:.0f}% of its seen points are over the container"
    )
    if out["route"] == "placed" and hold_steps:
        # What rocks on the spot looks at rest from above.
        ctx.tool("robot.wait_steps", steps=hold_steps)
    return out
