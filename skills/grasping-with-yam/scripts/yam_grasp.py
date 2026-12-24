# SPDX-License-Identifier: Apache-2.0
"""One captured YAM pick, using the selected hand's grasp frame and jaw travel."""

import math
from typing import Any, TypedDict

from gap import NodeContext


class Output(TypedDict):
    route: str
    pose: dict[str, Any]
    opening: float
    opening_m: float
    closed_opening: float
    lift_m: float
    command: float
    contact_opening: float
    hand_point: dict[str, float]
    hang_m: float
    object_offset: dict[str, float]


def _accepted(reply: dict) -> bool:
    return reply.get("outcome") in (None, "reached") and all(
        reply.get(key) is not False for key in ("completed", "reached", "success", "ok")
    )


def _opening(ctx):
    reading = ctx.tool("robot.get_gripper")
    value = reading.get("position")
    if (
        reading.get("measured") is not True
        or type(value) not in (int, float)
        or not 0 <= value <= 1
    ):
        return -1.0
    return float(value)


def run(
    ctx: NodeContext,
    grasp_point: dict,
    close_heading_deg: float,
    hover_z: float,
    lift_z: float,
    tilt_deg: float = 0.0,
    preshape: float = 1.0,
    close_steps: int = 4,
    settle_steps: int = 10,
    contact_m: float = 0.002,
    support_z: float | None = None,
    object_position: dict | None = None,
    motion_scale: float | None = None,
    arrive_m: float | None = None,
    lowest_m: float = 0.004,
    corrections: int = 2,
    hover_pose: dict | None = None,
    centre_pose: dict | None = None,
    centre_opening: float = 0.0,
    lift_pose: dict | None = None,
    preshape_slack: float | None = None,
    hand_offset: dict | None = None,
) -> Output:
    """Descend, close incrementally and compare measured openings through a vertical lift.

    The step counts and residual used to interpret the jaws follow our planner's
    grasp_with_regrasp. They are exposed for the task to adjust. A pick that
    ends without a hold sets down what the fingers may still have and opens them.

    With ``arrive_m``, a descent that ended further than this from ``grasp_point``
    is aimed again by what it was off, never lower than ``lowest_m`` over the support.
    Where the arm cannot reach that new aim, the jaws close where they stand.
    ``hover_pose`` replaces the upright hand over the object. Joints that stop short of their
    goals leave the hand high, and less so when it comes down from a hand tipped to its base.
    ``centre_pose`` is a quarter turn off the pinch. Closing to ``centre_opening`` there first
    pushes a round object to the middle of the pads, whatever the hand is off by. The pinch
    is then made where the hand stands, without aiming again.
    ``lift_pose`` replaces the vertical lift, for a hand that pitches to carry the object
    on its lower finger. The object then settles between the jaws, so only a closed hand
    counts as a slip. ``hand_offset`` is where the hand really is, seen from where the arm
    reports it. Targets, ``hand_point`` and ``object_offset`` all mean the real hand.
    """
    frame = ctx.tool("robot.grasp_frame", close_heading_deg=close_heading_deg, tilt_deg=tilt_deg)
    stroke = float(frame["stroke"])
    if not math.isfinite(stroke) or stroke <= 0:
        raise ValueError("Expected a positive jaw stroke in metres")
    if type(close_steps) is not int or close_steps <= 0:
        raise ValueError("close_steps counts the closing increments")
    if not math.isfinite(contact_m) or contact_m < 0:
        raise ValueError("Expected a nonnegative jaw residual in metres")
    contact = contact_m / stroke
    command = preshape
    closed_opening = -1.0
    lift_m = 0.0
    hand = {}
    hang_m = 0.0
    offset = {"x": 0.0, "y": 0.0, "z": 0.0}

    known = hand_offset or {"x": 0.0, "y": 0.0, "z": 0.0}

    def go(position, rotation):
        said = {k: position[k] - known[k] for k in "xyz"}
        pose = {"position": said, "rotation": rotation}
        return _accepted(ctx.tool("robot.go_to_pose", pose=pose))

    def move(z, xy):
        return go({"x": xy["x"], "y": xy["y"], "z": z}, frame["rotation"])

    def where():
        at = ctx.tool("robot.get_ee_pose")["pose"]["position"]
        return {k: at[k] + known[k] for k in "xyz"}

    def finish(route, pose, opening):
        return {
            "route": route,
            "pose": pose,
            "opening": opening,
            "opening_m": opening * stroke if opening >= 0 else -1.0,
            "closed_opening": closed_opening,
            "lift_m": lift_m,
            "command": command,
            "contact_opening": command + contact,
            "hand_point": hand,
            "hang_m": hang_m,
            "object_offset": offset,
        }

    def rejected():
        return finish("rejected", ctx.tool("robot.get_ee_pose")["pose"], _opening(ctx))

    ready = preshape_slack is not None and abs(_opening(ctx) - command) <= preshape_slack
    if not ready and not _accepted(ctx.tool("robot.set_gripper", position=command)):
        return rejected()
    if hover_pose:
        above = go(hover_pose["position"], hover_pose["rotation"])
    else:
        above = move(hover_z, grasp_point)
    if above and centre_pose:
        above = go(centre_pose["position"], centre_pose["rotation"]) and all(
            _accepted(ctx.tool("robot.set_gripper", position=opening))
            for opening in (centre_opening, preshape)
        )
    if above and centre_pose:
        # The object is now in the middle of the real hand, wherever the arm reports that to be.
        grasp_point = {**where(), "z": grasp_point["z"]}
    if not above or not move(grasp_point["z"], grasp_point):
        return rejected()
    aim = {k: float(grasp_point[k]) for k in "xyz"}
    lowest = min(aim["z"], (support_z or 0.0) + lowest_m)
    for _ in range(corrections if arrive_m is not None and not centre_pose else 0):
        at = where()
        off = {k: grasp_point[k] - at[k] for k in "xyz"}
        if math.hypot(*off.values()) <= arrive_m:
            break
        aim = {k: aim[k] + off[k] for k in "xyz"}
        aim["z"] = max(aim["z"], lowest)
        said = {"position": {k: aim[k] - known[k] for k in "xyz"}, "rotation": frame["rotation"]}
        if not ctx.tool("robot.check_motion_path", poses=[said])["reachable"]:
            break
        if not move(aim["z"], aim):
            return rejected()
    # Two readings distinguish a transient following error from residual opening.
    for step in range(1, close_steps + 1):
        command = preshape * (close_steps - step) / close_steps
        if not _accepted(ctx.tool("robot.set_gripper", position=command)):
            return rejected()
        readings = []
        for _ in range(2):
            ctx.tool("robot.wait_steps", steps=settle_steps)
            readings.append(_opening(ctx))
        closed_opening = readings[-1]
        if min(readings) > command + contact:
            break

    hand = where()
    if support_z is not None:
        hang_m = max(0.0, hand["z"] - support_z)
    if object_position:
        offset = {k: object_position[k] - hand[k] for k in "xyz"}
        if centre_pose:
            # It was measured before the squeeze, which has since brought it to the hand's middle.
            offset.update(x=0.0, y=0.0)
    if motion_scale is not None:
        ctx.tool("robot.set_motion_scale", scale=motion_scale)
    if lift_pose:
        lifted = go(lift_pose["position"], lift_pose["rotation"])
    else:
        lifted = move(lift_z, hand)
    if not lifted:
        return rejected()
    first = _opening(ctx)
    ctx.tool("robot.wait_steps", steps=settle_steps)
    opening = _opening(ctx)
    pose = ctx.tool("robot.get_ee_pose")["pose"]
    lift_m = pose["position"]["z"] + known["z"] - hand["z"]
    if min(readings + [first, opening]) < 0:
        route = "unverified"
    elif min(readings) <= command + contact:
        route = "empty" if max(readings) <= contact else "unverified"
    elif min(first, opening) <= command + contact:
        route = "slipped"
    elif not lift_pose and max(closed_opening, first) - opening > contact:
        route = "slipped"
    elif lift_m > 0 and (lift_pose or max(closed_opening, opening) < preshape):
        route = "possible_hold"
    else:
        route = "unverified"
    result = finish(route, pose, opening)
    if route != "possible_hold":
        if motion_scale is not None:
            ctx.tool("robot.set_motion_scale", scale=1.0)
        # Lower first if the fingers may still have something, so it is not dropped from the lift.
        lowered = route != "empty" and opening > command + contact and move(hand["z"], hand)
        ctx.tool("robot.set_gripper", position=1.0)
        if lowered:
            move(lift_z, hand)
        result["pose"] = ctx.tool("robot.get_ee_pose")["pose"]
    return result
