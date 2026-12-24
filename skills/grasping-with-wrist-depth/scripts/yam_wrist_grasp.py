# SPDX-License-Identifier: Apache-2.0
"""Wrist-guided YAM pick. Derived from grasping-with-yam 0.2.0 and Grasp Reflex."""

import math
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy.spatial.transform import Rotation


class Output(TypedDict):
    route: str
    wrist_views: int
    wrist_fits: int
    wrist_shift: dict[str, float]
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
    target_obb: dict,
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
    """Refine a near-round target in XY at hover and on descent, close and test lift.

    target_obb is a world-frame center, orientation (xyzw) and half-extents in metres.
    The arm-local look tool returns registered RGB-D frames with optical poses.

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

    stats = {"wrist_views": 0, "wrist_fits": 0, "wrist_shift": point(np.zeros(3))}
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
            **stats,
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
    if above and not centre_pose and target_obb and not tilt_deg:
        grasp_point, shift, above = refine(
            ctx, target_obb, grasp_point, known, preshape, stroke, move, stats
        )
        stats["wrist_shift"] = point(shift)
        if object_position:
            object_position = point(xyz(object_position) + shift)
        if lift_pose:
            lift_pose = dict(lift_pose, position=point(xyz(lift_pose["position"]) + shift))
    elif above:
        above = move(grasp_point["z"], grasp_point)
    if not above:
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
        said = {
            "position": {k: aim[k] - known[k] for k in "xyz"},
            "rotation": frame["rotation"],
        }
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


def xyz(values):
    return np.array([values[k] for k in "xyz"], float)


def point(v):
    return dict(zip("xyz", map(float, v), strict=True))


def matrix(pose):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat([pose["rotation"][k] for k in "xyzw"]).as_matrix()
    t[:3, 3] = xyz(pose["position"])
    return t


def wrist_points(frame, hand, gap):
    """Back-project near the pads. Mask the measured jaw positions in the moving hand's frame."""
    z = np.asarray(frame["depth"], float).squeeze()
    k, camera = np.asarray(frame["intrinsics"], float).reshape(3, 3), matrix(frame["pose"])
    if z.ndim != 2 or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError("Expected metric depth and camera intrinsics")
    step = max(1, z.shape[1] // 160)
    z = z[::step, ::step]
    v, u = np.where(np.isfinite(z) & (z > 0))
    p = np.c_[(step * u - k[0, 2]) / k[0, 0], (step * v - k[1, 2]) / k[1, 1], np.ones(len(u))]
    p = (p * z[v, u, None]) @ camera[:3, :3].T + camera[:3, 3]
    local = (p - hand[:3, 3]) @ hand[:3, :3]
    finger = (
        (np.abs(local[:, 0]) < 0.024)
        & (np.abs(local[:, 1]) > gap / 2 - 0.003)
        & (local[:, 2] < 0.008)
    )
    return p[~finger]


def fit_surface(points, expected, radii, axes, sigma=0.018):
    """Fit a rounded surface, retaining the planner's shape as a soft prior.

    Distances are radial residuals in ellipsoid coordinates scaled to metres. Alternating
    robust weights and Gauss-Newton lets the centre move without chasing the visible cap's
    centroid. The last four nuisance variables absorb size and heading errors in the box.
    """
    r = np.asarray(radii, float)
    if r.shape != (3,) or not np.all(np.isfinite(r) & (r > 0)):
        return None
    p = (points - expected) @ axes
    keep = (
        (p[:, 2] > -0.65 * r[2])
        & (p[:, 2] < r[2] + 0.018)
        & (np.linalg.norm(p[:, :2] / (r[:2] + 0.035), axis=1) < 1.05)
    )
    p = p[keep]
    if len(p) < 32:
        return None
    p = p[:: max(1, len(p) // 800)]
    x = np.zeros(7)
    prior = np.diag(1.0 / np.array([sigma, sigma, 0.005, 0.004, 0.004, 0.003, 0.20]) ** 2)
    for scale in (0.019, 0.014, 0.010, 0.007, 0.005, 0.004, 0.003, 0.003):
        c, s = np.cos(x[6]), np.sin(x[6])
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        a = np.maximum(r + x[3:6], r * 0.55)
        q = (p - x[:3]) @ rot
        norm = np.maximum(np.linalg.norm(q / a, axis=1), 1e-8)
        err = (norm - 1) * r.mean()
        normal = q / a**2 * (r.mean() / norm)[:, None]
        jac = np.c_[
            -normal @ rot.T, -normal * q / a, normal[:, 0] * q[:, 1] - normal[:, 1] * q[:, 0]
        ]
        weight = (1 + (err / scale) ** 2) ** -2
        # Neighbouring depth samples are correlated.
        info = weight * (50 / len(p)) / 0.003**2
        h = (jac.T * info) @ jac + prior
        x -= np.linalg.solve(h, (jac.T * info) @ err + prior @ x)
    share = float(np.mean(np.abs(err) < 0.005))
    if not np.isfinite(x).all() or share < 0.30:
        return None
    covariance = axes @ np.linalg.inv(h)[:3, :3] @ axes.T
    return dict(
        center=expected + axes @ x[:3],
        radii=r + x[3:6],
        share=share,
        sigma=np.sqrt(np.diag(covariance)),
        yaw_delta=float(x[6]),
    )


def measure(images, hand, gap, expected, radii, axes, sigma):
    """A missing/incomplete view contributes no update. The previous pose remains usable."""
    if not isinstance(images, dict):
        return None
    cams = images.get("cameras")
    if not isinstance(cams, (list, tuple, dict)):
        return None
    for frame in cams.values() if isinstance(cams, dict) else cams:
        if not isinstance(frame, dict) or not (
            frame.get("wrist_registration")
            or str(frame.get("name", "")).endswith("_wrist")
            or (len(cams) == 1 and not frame.get("name"))
        ):
            continue
        try:
            points = wrist_points(frame, hand, gap)
            return fit_surface(points, expected, radii, axes, sigma)
        except (KeyError, TypeError, ValueError, IndexError, np.linalg.LinAlgError):
            continue
    return None


def refine(ctx, target, grasp, known, pre, stroke, move, stats):
    axes = matrix({"position": target["center"], "rotation": target["orientation"]})[:3, :3]
    radii = xyz(target["extent"])
    expected = xyz(target["center"])
    plan = xyz(grasp)
    roundness = min(radii) / max(max(radii), 1e-8)
    # The section selected by the planner can be off-centre on asymmetric fruit.
    # Preserve that section on long plan-view shapes.
    aspect = min(radii[:2]) / max(max(radii[:2]), 1e-8)
    if roundness < 0.40 or aspect < 0.70:
        return grasp, np.zeros(3), move(grasp["z"], grasp)
    bias = (plan - expected)[:2] * (1.0 - min(1.0, roundness / 0.68))
    z = plan[2]
    hand_shift = xyz(known)
    aim = plan.copy()
    seen = False

    def look(gap, sigma):
        nonlocal expected, aim, seen
        hand = matrix(ctx.tool("robot.get_ee_pose")["pose"])
        images = ctx.tool("robot.look")
        stats["wrist_views"] += 1
        fit = measure(images, hand, gap, expected - hand_shift, radii, axes, sigma)
        if fit is None:
            return None
        stats["wrist_fits"] += 1
        found = fit["center"] + hand_shift
        gain = fit["share"] / (fit["share"] + (fit["sigma"][:2] / sigma) ** 2)
        expected[:2] += gain * (found[:2] - expected[:2])
        aim[:2] = expected[:2] + bias
        seen = True

    look(pre * stroke, 0.020)
    # The second view precedes the final descent into the camera's near blind region.
    if not move(z + 0.036, point(aim)):
        return grasp, np.zeros(3), False
    look(pre * stroke, 0.007 if seen else 0.020)
    if not move(z, point(aim)):
        return grasp, np.zeros(3), False
    return point(aim), aim - plan, True
