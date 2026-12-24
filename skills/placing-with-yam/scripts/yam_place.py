# SPDX-License-Identifier: Apache-2.0
"""Carry with the measured YAM wrist attitude and report the release separately from landing."""

import math
from typing import TypedDict

from gap import NodeContext

TURNS_DEG = (0, 30, -30, 60, -60, 90, -90, 180)
"""Wrist turns about the vertical to consider for the carry, smallest first."""
LEANS_DEG = (0, 10, 20, 30)
"""Further lean about the closing axis to consider for each of them."""


class Output(TypedDict):
    route: str
    pose: dict
    release_pose: dict
    opening_before: float
    opening_after: float
    lost_at: str
    note: str


def _opening(reply: dict | None) -> float:
    """The station reports normalized measured travel. -1 denotes a missing reading."""
    if not isinstance(reply, dict):
        return -1.0
    value = reply.get("position")
    if reply.get("measured") is not True or type(value) not in (int, float):
        return -1.0
    return float(value) if math.isfinite(value) and 0 <= value <= 1 else -1.0


def _refused(reply: dict) -> bool:
    return any(reply.get(k) is False for k in ("completed", "success", "reached", "ok")) or (
        reply.get("outcome") not in (None, "reached")
    )


def _turned(q: dict, v: list, back: bool = False) -> list:
    """``v`` turned by the unit quaternion ``q``, or turned back."""
    sign = -1 if back else 1
    w, x, y, z = q["w"], sign * q["x"], sign * q["y"], sign * q["z"]
    tx, ty, tz = 2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])
    return [
        v[0] + w * tx + y * tz - z * ty,
        v[1] + w * ty + z * tx - x * tz,
        v[2] + w * tz + x * ty - y * tx,
    ]


def _across(offset: dict, close_heading_deg: float) -> list:
    """The object's offset from the hand once the jaws have centred it along their closing axis."""
    a = math.radians(close_heading_deg)
    side = offset["y"] * math.cos(a) - offset["x"] * math.sin(a)
    return [-side * math.sin(a), side * math.cos(a), offset.get("z", 0.0)]


def _centred(point: dict, offset: dict, degrees: float) -> dict:
    """The TCP that puts the object's centre, not the hand, over ``point`` after the turn."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    x, y = c * offset["x"] - s * offset["y"], s * offset["x"] + c * offset["y"]
    return {**point, "x": point["x"] - x, "y": point["y"] - y}


def run(
    ctx: NodeContext,
    release_point: dict,
    travel_z: float,
    contact_opening: float | None = None,
    hang_m: float = 0.0,
    floor_z: float | None = None,
    object_offset: dict | None = None,
    close_heading_deg: float | None = None,
    tilt_deg: float = 0.0,
    motion_scale: float | None = None,
    carry_pose: dict | None = None,
    release_pose: dict | None = None,
    hand_offset: dict | None = None,
    held_offset: dict | None = None,
) -> Output:
    """Take a held object to a world TCP point in metres, open, and withdraw vertically.

    With ``close_heading_deg``, the hand's present closing heading, the arm is asked beforehand
    which wrist turn and lean reach the release, starting from ``tilt_deg``. Without it the
    measured attitude is kept. ``carry_pose`` and ``release_pose`` are full TCP poses, already
    checked and centred by the caller, that replace the crossing and the descent. Where the two
    are the same, the hand then goes down to ``release_point``, with the object as
    ``object_offset`` measured it in the hand over that point.
    ``hand_offset`` is where the hand really is, seen from where the arm reports it.
    ``held_offset`` is the object's centre from the tool centre in the hand's own frame, as it
    was measured after the lift. With it the object goes over ``release_point`` as it was
    measured, at whatever attitude the hand lets go, and ``object_offset`` is not used.
    """
    known = hand_offset or {"x": 0.0, "y": 0.0, "z": 0.0}

    def said(point: dict) -> dict:
        """The point to command so that the real hand arrives at ``point``."""
        return {k: float(point[k]) - known[k] for k in "xyz"}

    start = ctx.tool("robot.get_ee_pose")["pose"]
    rotation = start["rotation"]
    target = said(release_point)
    height = float(travel_z) + hang_m
    if floor_z is not None:
        target["z"] = max(target["z"], floor_z + hang_m + 0.005)
        height = max(height, target["z"])
    if hang_m and start["position"]["z"] > height - 0.01:
        # High enough already. Another move would only add time with the object in the air.
        height = start["position"]["z"]
    out: Output = {
        "route": "rejected",
        "pose": start,
        "release_pose": {},
        "opening_before": -1.0,
        "opening_after": -1.0,
        "lost_at": "",
        "note": "",
    }

    def move(leg: str, position: dict, turned: dict | None = None) -> bool:
        pose = {"position": position, "rotation": turned or rotation}
        reply = ctx.tool("robot.go_to_pose", pose=pose)
        if _refused(reply):
            out["pose"] = ctx.tool("robot.get_ee_pose")["pose"]
            out["note"] = f"{leg}: " + str(reply.get("reason") or "move did not complete")
            return False
        return True

    def lost(leg: str) -> bool:
        """Whether the jaws closed past the object on this leg, then opened where they are."""
        if contact_opening is None:
            return False
        reading = _opening(ctx.tool("robot.get_gripper"))
        if not 0 <= reading <= contact_opening:
            return False
        ctx.tool("robot.set_gripper", position=1.0)
        out.update(
            route="slipped",
            opening_before=reading,
            opening_after=_opening(ctx.tool("robot.get_gripper")),
            pose=ctx.tool("robot.get_ee_pose")["pose"],
            lost_at=leg,
            note=f"Jaw contact was lost during the {leg}.",
        )
        return True

    here = start["position"]
    offset = object_offset or {"x": 0.0, "y": 0.0}
    measured = (
        [float(held_offset[k]) for k in "xyz"]
        if held_offset and all(k in held_offset for k in "xyz")
        else None
    )

    def under(point: dict, attitude: dict) -> dict:
        """The TCP that puts the object as measured over ``point`` with the hand at ``attitude``."""
        x, y, _ = _turned(attitude, measured)
        return {**point, "x": point["x"] - x, "y": point["y"] - y}

    aim = rotation
    over = under(target, aim) if measured else _centred(target, offset, 0)
    legs = [({**here, "z": height}, rotation)] if here["z"] != height else []
    if carry_pose and release_pose:
        low, vertical = target["z"], carry_pose == release_pose
        carry_pose = {**carry_pose, "position": said(carry_pose["position"])}
        legs, target, height = [], said(release_pose["position"]), carry_pose["position"]["z"]
        if vertical:
            # The same attitude all the way. What was measured at the grasp says where the object
            # is in the hand, and it is let go low.
            down = {**target, "z": min(height, low)}
            if measured:
                down = under({**said(release_point), "z": down["z"]}, carry_pose["rotation"])
            elif object_offset and close_heading_deg is not None:
                held = _turned(rotation, _across(object_offset, close_heading_deg), back=True)
                held = _turned(carry_pose["rotation"], held)
                over = said(release_point)
                down.update(x=over["x"] - held[0], y=over["y"] - held[1])
            route = [
                {**carry_pose, "position": {**down, "z": height}},
                {**carry_pose, "position": down},
            ]
            if ctx.tool("robot.check_motion_path", poses=route)["reachable"]:
                carry_pose, target = route[0], down
        elif measured:
            # The planner put the object over the point as it lay before the pick. Each pose is
            # moved so that the object as it was measured comes there.
            goal = said(release_point)
            route = [
                {**pose, "position": {**under(goal, pose["rotation"]), "z": pose["position"]["z"]}}
                for pose in (carry_pose, {**release_pose, "position": target})
            ]
            if ctx.tool("robot.check_motion_path", poses=route)["reachable"]:
                carry_pose, target = route[0], route[1]["position"]
    elif close_heading_deg is not None:
        # Turned right round, the same lean about the closing axis tips the hand the other way.
        ways = [
            (turn, (tilt_deg + lean) * (-1 if turn == 180 else 1))
            for lean in LEANS_DEG
            for turn in TURNS_DEG
        ]
        for turn, lean in ways:
            frame = ctx.tool(
                "robot.grasp_frame", close_heading_deg=close_heading_deg + turn, tilt_deg=lean
            )
            aim = frame["rotation"]
            over = under(target, aim) if measured else _centred(target, offset, turn)
            route = [*legs, ({**over, "z": height}, aim), (over, aim)]
            path = ctx.tool(
                "robot.check_motion_path",
                poses=[{"position": p, "rotation": r} for p, r in route],
            )
            if path["reachable"]:
                break
            out["note"] = "preview: " + str(path.get("reason") or "no reachable path")
        else:
            # Put the object back where it was picked, so it can be found and tried again.
            if floor_z is not None:
                move("set down", {**here, "z": floor_z + hang_m + 0.005})
            ctx.tool("robot.set_gripper", position=1.0)
            move("rise", here)
            out["pose"] = ctx.tool("robot.get_ee_pose")["pose"]
            return out
        out["note"] = ""
    if motion_scale is not None:
        ctx.tool("robot.set_motion_scale", scale=motion_scale)
    try:
        if legs and not move("lift", legs[0][0]) or lost("lift"):
            return out
        if carry_pose and release_pose:
            if not move("carry", carry_pose["position"], carry_pose["rotation"]) or lost("carry"):
                return out
            rotation = release_pose["rotation"]
            if carry_pose != {**release_pose, "position": target} and not move("lower", target):
                return out
        else:
            rotation, target = aim, over
            if not move("carry", {**target, "z": height}) or lost("carry"):
                return out
            if target["z"] != height and not move("lower", target):
                return out

        release = ctx.tool("robot.get_ee_pose")["pose"]
        out["release_pose"] = out["pose"] = release
        before = out["opening_before"] = _opening(ctx.tool("robot.get_gripper"))
        command = ctx.tool("robot.set_gripper", position=1.0)
        after = out["opening_after"] = _opening(ctx.tool("robot.get_gripper"))
    finally:
        if motion_scale is not None:
            ctx.tool("robot.set_motion_scale", scale=1.0)
    if _refused(command):
        out["note"] = str(command.get("reason") or "open command did not complete")
        return out

    # The arm can settle off target. Retract from the measured XY to avoid a lateral correction.
    actual = release["position"]
    if carry_pose and release_pose:
        # Straight up, as far as the arm reaches there. From above the rim there is no need to.
        for z in (height, travel_z):
            up = {**release, "position": {**actual, "z": float(z)}}
            if (
                actual["z"] < travel_z
                and ctx.tool("robot.check_motion_path", poses=[up])["reachable"]
            ):
                move("withdraw", up["position"], up["rotation"])
                break
    elif actual["z"] != height and not move("withdraw", {**actual, "z": height}):
        return out
    out["pose"] = ctx.tool("robot.get_ee_pose")["pose"]
    if before < 0 or after < 0:
        out.update(route="unverified", note="Missing measured jaw travel.")
    elif contact_opening is not None and before <= contact_opening:
        out.update(
            route="slipped",
            lost_at="lower",
            note="Jaw contact was lost before the open command.",
        )
    elif before in (0, 1):
        out.update(route="unverified", note="The jaws started fully open or fully closed.")
    elif after <= before:
        out.update(route="not_released", note="The measured jaw opening did not increase.")
    else:
        out.update(
            route="released", note="The jaws opened. Check the object's location separately."
        )
    return out
