# The phase order is the synchronized clamp of dual-arm-dlo-collision-avoidance
# (github.com/muhammad-mahad/dual-arm-dlo-collision-avoidance, simulation/demo_pick_cube.py phases P12-P16:
# receiver approaches, both clamp, giver releases, retreat; MIT). No code is copied: here the receiver's hold
# is confirmed from its jaw opening (and an optional short pull) before the giver opens, and the object is
# checked to stay in the receiver's hand after the giver backs out.
"""Hand an object from one arm to the other: the giver lets go only after the receiver's grip is confirmed."""

from __future__ import annotations

import importlib.util
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

logger = logging.getLogger(__name__)

APPROACH = 0.06
"""Receiver pre-grasp distance back along its approach axis [m]."""

EMPTY = 0.05
"""Jaw opening (robot.get_gripper position, 0 closed .. 1 open) at or under which a hand holds nothing."""

RETREAT = 0.06
"""How far the giver backs out after letting go [m]."""

SETTLE_STEPS = 60
"""Simulator steps to wait after a jaw command, where the connector has robot.wait_steps."""

MARGIN = 0.010
"""Least arm-to-arm clearance (checking-dual-arm-clearance's capsules) the receiver's approach is
predicted to keep and its arms read at the grasp before it closes [m]. tuned_on: YAM station twin,
cross-arm collisions on: without it two of four handed_over runs closed with the arms' meshes
0.1 and 0.3 mm apart."""

MODEL_GAP = 0.005
"""Added to ``margin`` for every capsule reading: the capsules read more clearance than the arms'
meshes have. tuned_on: YAM station twin, capsules 9-13 mm where the mesh gap polled at the grasp
was 4.8-6.3 mm."""

PRESENT_FRACTIONS = (1.0, 0.5)
"""Fractions of the presentation turn tried before the giver keeps its yaw (no IK for the full turn)."""

SWEEP = 3
"""Receiver jaw openings checked from open down to the expected closed opening: its fingertips
sweep towards the giver's while it closes. tuned_on: YAM station twin, where the arms read 18 and
15 mm apart at the grasp with the jaws open and 2.5 and 0.5 mm once closed."""

SHIFTS = (0.0, 0.03, -0.03, 0.06, -0.06, 0.09, -0.09, 0.12, -0.12)
"""Handover point moves tried along the line from the giver's to the receiver's tool centre [m]
(positive towards the receiver) when an arm has no IK solution there."""

YAWS_DEG = (0.0, 25.0, -25.0, 45.0, -45.0)
"""Receiver approach turns about the vertical tried (the whole grasp pose turned about the grasp
point) when the clearance margin is not kept."""

MAX_APPROACHES = 3
"""Receiver approaches made (each backed off when the measured margin fails) before no_clearance."""

ROUTES = ("handed_over", "receiver_missed", "dropped", "unreachable", "no_clearance")


class Output(TypedDict):
    route: str
    detail: str
    receiver_grip: float
    giver_grip: float
    handover_shift_m: float
    approach_yaw_deg: float
    present_yaw_deg: float
    min_clearance_m: float


def _pose(r: Any) -> dict[str, Any]:
    return r.get("pose", r) if isinstance(r, dict) else r


def _xyz(p: dict[str, Any]) -> np.ndarray:
    return np.array([float(p["position"][k]) for k in "xyz"])


def _refusal(reply: Any) -> str:
    if not isinstance(reply, dict):
        return ""
    if reply.get("outcome") not in (None, "reached"):
        return f"{reply['outcome']}: {reply.get('reason', '')}".rstrip(": ")
    if reply.get("reached") is False or reply.get("success") is False:
        return str(reply.get("reason") or "the move reported failure")
    return ""


def _tool_z(q: dict[str, float]) -> np.ndarray:
    w, x, y, z = (float(q[k]) for k in "wxyz")
    return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])


def _yawed(q: dict[str, float], deg: float) -> dict[str, float]:
    """q turned by deg about the world vertical (quaternion product Rz * q)."""
    h = math.radians(deg) / 2
    cw, cz = math.cos(h), math.sin(h)
    w, x, y, z = (float(q[k]) for k in "wxyz")
    return {"w": cw * w - cz * z, "x": cw * x - cz * y, "y": cw * y + cz * x, "z": cw * z + cz * w}


def _rz(v: np.ndarray, deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])


def _vec(p: np.ndarray) -> dict[str, float]:
    return dict(zip("xyz", map(float, p), strict=True))


def _clearance_module():
    name = "rsh_clamp_check_clearance"
    if name in sys.modules:
        return sys.modules[name]
    roots = [Path(__file__).resolve().parents[2]]
    for entry in os.environ.get("GAP_SKILLS_PATH", "").split(os.pathsep):
        if entry:
            roots += [Path(entry) / "skills", Path(entry)]
    for root in roots:
        path = root / "checking-dual-arm-clearance" / "scripts" / "check_clearance.py"
        if path.is_file():
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            return module
    raise RuntimeError("checking-dual-arm-clearance is not installed")


def clearance(
    ctx, arm: int, other: int, poses: list[dict] | None, grip: float = 1.0
) -> tuple[float, str]:
    """Least capsule clearance between ``arm`` (along ``poses``, or standing; jaws at ``grip``) and
    ``other`` standing [m], from checking-dual-arm-clearance; nan when it cannot tell."""
    kw: dict[str, Any] = {"arm_a": arm, "arm_b": other, "grip_a": float(grip)}
    if poses:
        kw["poses_a"] = {
            "waypoints": [
                {
                    "pose": {k: v for k, v in p.items() if k != "joint"},
                    "cartesian": not p.get("joint"),
                }
                for p in poses
            ]
        }
    try:
        out = _clearance_module().run(ctx, **kw)
    except Exception as exc:
        return math.nan, f"clearance check failed ({exc})"
    if out.get("route") == "unknown":
        return math.nan, str(out.get("detail", "unknown"))
    return float(out["min_clearance_m"]), f"{out.get('closest_link_a')}-{out.get('closest_link_b')}"


CLEARANCE = clearance
"""The clearance predictor; tests replace it."""


def swept_clearance(ctx, arm: int, other: int, poses, closed: float) -> tuple[float, str]:
    """The least of ``CLEARANCE`` over SWEEP jaw openings from open to ``closed``; nan if any is."""
    best, where = math.inf, ""
    for grip in np.linspace(1.0, max(0.0, min(1.0, closed)), SWEEP):
        d, w = CLEARANCE(ctx, arm, other, poses, float(grip))
        if math.isnan(d):
            return math.nan, w
        if d < best:
            best, where = d, f"{w} at jaws {grip:.2f}"
    return best, where


FAR_BAND = (0.1, 0.5)
"""The receiver's band on the object along the handover axis, as fractions of the object's length
from its centre away from the giver (the far 40%; the giver is to hold the near 40%)."""

FAR_STEPS = (0.30, 0.35, 0.40, 0.45, 0.50)
"""Receiver tool-centre depths tried inside FAR_BAND, nearest the middle of the band first; a deeper
one lets the closed fingertips pass under the giver's when they cannot clear them sideways."""

FINGERTIP = (-0.030, 0.012, 0.012, 0.008)
"""One closed fingertip as a box in the hand's frame [m]: along the approach from 30 mm behind the
tool centre to 12 mm past it, 12 mm either side across the jaws, 8 mm thick outward from the
object's face (linear_4310 blade tips with their 13 mm proud A-frame, rounded up)."""

BOX_GAP = 0.001
"""Both hands' closed fingertip boxes are grown by this before the overlap test, so they must stay
2 mm apart [m]."""

TILTS_DEG = (0.0, 30.0, 60.0, 90.0)
"""Receiver approach tilts from square to the handover axis towards coming in past the far end."""

MAX_WIDTH = 0.09
"""Widest object face the receiver's jaws are asked to close across [m] (linear_4310 opens 95 mm)."""


def _quat_mat(q: dict[str, float]) -> np.ndarray:
    w, x, y, z = (float(q[k]) for k in "wxyz")
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def fingertip_boxes(
    tcp, approach, close, width: float
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The two closed fingertips of a hand at ``tcp`` closed to ``width`` as (centre, axes rows, half sizes)."""
    a = np.asarray(approach, float) / np.linalg.norm(approach)
    c = np.asarray(close, float) / np.linalg.norm(close)
    c = c - np.dot(c, a) * a
    c = c / np.linalg.norm(c)
    across = np.cross(a, c)
    back, front, half_across, thick = FINGERTIP
    boxes = []
    for side in (1.0, -1.0):
        centre = (
            np.asarray(tcp, float) + a * (back + front) / 2 + side * c * (width / 2 + thick / 2)
        )
        boxes.append(
            (
                centre,
                np.stack([a, c, across]),
                np.array([(front - back) / 2, thick / 2, half_across]),
            )
        )
    return boxes


def boxes_overlap(b1, b2, gap: float = 0.0) -> bool:
    """Separating-axis test of two oriented boxes, each grown by ``gap``."""
    (c1, r1, h1), (c2, r2, h2) = b1, b2
    h1, h2, d = h1 + gap, h2 + gap, c2 - c1
    axes = [*r1, *r2] + [np.cross(u, v) for u in r1 for v in r2]
    for ax in axes:
        n = np.linalg.norm(ax)
        if n < 1e-9:
            continue
        ax = ax / n
        if abs(np.dot(d, ax)) > np.sum(h1 * np.abs(r1 @ ax)) + np.sum(h2 * np.abs(r2 @ ax)):
            return False
    return True


def presentation_yaw(ctx, object_obb: dict[str, Any], giver_arm: int, receiver_arm: int) -> float:
    """The turn about the vertical [deg, -90..90] that points the giver's closing axis at the
    receiver's tool centre, so the receiver comes in along it from the side away from the giver's
    wrist and closes square to the giver's jaws."""
    g = {"arm_id": int(giver_arm)} if giver_arm else {}
    r = {"arm_id": int(receiver_arm)} if receiver_arm else {}
    ref = ctx.tool("robot.grasp_frame", close_heading_deg=0.0, **g)
    c_loc = _quat_mat(ref["rotation"]).T @ np.array([float(ref["close_axis"][k]) for k in "xyz"])
    g_close = _quat_mat(_pose(ctx.tool("robot.get_ee_pose", **g))["rotation"]) @ c_loc
    centre = np.array([float(object_obb["center"][k]) for k in "xyz"])
    towards = centre - _xyz(_pose(ctx.tool("robot.get_ee_pose", **r)))
    if math.hypot(g_close[0], g_close[1]) < 0.3 or math.hypot(towards[0], towards[1]) < 1e-6:
        return 0.0
    d = math.degrees(math.atan2(towards[1], towards[0]) - math.atan2(g_close[1], g_close[0]))
    return (d + 90.0) % 180.0 - 90.0


def plan_receiver_grasp(
    ctx, object_obb: dict[str, Any], giver_arm: int, receiver_arm: int, ik
) -> dict[str, Any]:
    """A receiver grasp on the far band of the held object whose closed fingertips clear the giver's.

    The handover axis is the object's box axis nearest the giver's approach; the receiver closes
    across one of the two other axes, approaching square to it or tilted towards the far end; the
    least tilt first and, at one tilt, the closing axis square to the giver's jaws first. Returns {pose, approach, close, detail} or
    {pose: None, detail}. ``ik(arm, position, rotation)`` says whether an arm reaches a pose."""
    g = {"arm_id": int(giver_arm)} if giver_arm else {}
    r = {"arm_id": int(receiver_arm)} if receiver_arm else {}
    centre = np.array([float(object_obb["center"][k]) for k in "xyz"])
    rows = _quat_mat(object_obb.get("orientation") or {"w": 1, "x": 0, "y": 0, "z": 0}).T
    half = np.array([float(object_obb["extent"][k]) for k in "xyz"])

    # The hand's own approach / close axes in its tool frame, read off a known grasp frame.
    ref = ctx.tool("robot.grasp_frame", close_heading_deg=0.0, **g)
    ref_m = _quat_mat(ref["rotation"])
    a_loc = ref_m.T @ np.array([float(ref["approach"][k]) for k in "xyz"])
    c_loc = ref_m.T @ np.array([float(ref["close_axis"][k]) for k in "xyz"])
    gp = _pose(ctx.tool("robot.get_ee_pose", **g))
    g_m = _quat_mat(gp["rotation"])
    g_app, g_close, g_tcp = g_m @ a_loc, g_m @ c_loc, _xyz(gp)
    i_h = int(np.argmax(np.abs(rows @ g_app)))
    h = rows[i_h] * np.sign(rows[i_h] @ g_app)
    length = 2 * half[i_h]
    g_width = 2 * half[int(np.argmax(np.abs(rows @ g_close)))]
    giver_boxes = fingertip_boxes(g_tcp, g_app, g_close, g_width)
    mid = centre + h * length * sum(FAR_BAND) / 2
    giver_at = float(np.dot(g_tcp - centre, h)) / length
    r_tcp = _xyz(_pose(ctx.tool("robot.get_ee_pose", **r)))
    towards = mid - r_tcp
    towards = towards / max(np.linalg.norm(towards), 1e-9)
    depths = [f for f in FAR_STEPS if FAR_BAND[0] <= f <= FAR_BAND[1]]

    candidates = []
    for i_c in (k for k in range(3) if k != i_h):
        if 2 * half[i_c] > MAX_WIDTH:
            continue
        close = rows[i_c]
        side = rows[3 - i_h - i_c]
        square = abs(float(np.dot(close, g_close)))
        for tilt in TILTS_DEG:
            t = math.radians(tilt)
            for s in (1.0, -1.0):
                app = math.cos(t) * s * side - math.sin(t) * h
                facing = float(np.dot(app, towards))
                if tilt == 90.0 and s < 0:
                    continue
                candidates.append((tilt, round(square, 2), -facing, app, close, 2 * half[i_c]))
    candidates.sort(key=lambda c: c[:3])
    tried = []
    for tilt, square, neg_facing, app, close, width in candidates:
        label = (
            f"close |cos| {square:.2f} to the giver's, tilt {tilt:.0f}, facing {-neg_facing:+.2f}"
        )
        if -neg_facing < -0.1:
            tried.append(f"{label}: wrist beyond the object")
            continue
        clear = [
            f
            for f in depths
            if not any(
                boxes_overlap(b, gb, BOX_GAP)
                for b in fingertip_boxes(centre + h * length * f, app, close, width)
                for gb in giver_boxes
            )
        ]
        if not clear:
            tried.append(f"{label}: fingertips overlap the giver's at every depth")
            continue
        heading = math.degrees(math.atan2(close[1], close[0]))
        frame = ctx.tool("robot.grasp_frame", approach=_vec(app), close_heading_deg=heading, **r)
        got = np.array([float(frame["close_axis"][k]) for k in "xyz"])
        if abs(float(np.dot(got, close))) < 0.95:
            tried.append(f"{label}: no frame closes across that axis")
            continue
        for f in clear:
            point = centre + h * length * f
            for key in ("rotation", "rotation_flipped"):
                rot = frame[key]
                if ik(r, point - APPROACH * app, rot) and ik(r, point, rot):
                    return {
                        "pose": {"position": _vec(point), "rotation": rot},
                        "approach": app,
                        "close": close,
                        "detail": f"receiver grasp at {f:.0%} of the length past the centre "
                        f"(giver at {giver_at:+.0%}), {label}",
                        "tried": tried,
                    }
        tried.append(f"{label}: no IK at depths {', '.join(f'{f:.0%}' for f in clear)}")
    return {
        "pose": None,
        "detail": "; ".join(tried) or "no receiver closing axis fits the object",
        "tried": tried,
    }


def run(
    ctx: NodeContext,
    receiver_pose: dict[str, Any] | None = None,
    giver_arm: int = 0,
    receiver_arm: int = 1,
    approach_axis: list[float] | None = None,
    approach: float = APPROACH,
    retreat: float = RETREAT,
    empty: float = EMPTY,
    margin: float = MARGIN,
    closed_grip: float = -1.0,
    object_obb: dict[str, Any] | None = None,
    present: bool = True,
) -> Output:
    """receiver_pose: the receiver's grasp pose on the held object (from a handover planner such as
    handing-over-between-arms); approach_axis: the receiver's approach direction (default its tool z);
    closed_grip: the receiver's expected jaw opening on the object (default: the giver's, which
    holds the same object); object_obb: the held object's box where it is now - when given, the
    receiver's grasp is planned here (plan_receiver_grasp) and receiver_pose / approach_axis are not used;
    present: with object_obb, the giver first turns the object about the vertical so its jaws' closing
    axis points at the receiver (presentation_yaw)."""
    if int(giver_arm) == int(receiver_arm):
        raise ValueError("giver_arm and receiver_arm must differ")
    g = {"arm_id": int(giver_arm)} if giver_arm else {}
    r = {"arm_id": int(receiver_arm)} if receiver_arm else {}
    out: Output = {
        "route": "unreachable",
        "detail": "",
        "receiver_grip": -1.0,
        "giver_grip": -1.0,
        "handover_shift_m": 0.0,
        "approach_yaw_deg": 0.0,
        "present_yaw_deg": 0.0,
        "min_clearance_m": math.nan,
    }
    notes: list[str] = []

    def finish(route: str, why: str) -> Output:
        out["route"], out["detail"] = route, "; ".join([why, *notes])
        logger.info("handing-over-with-synchronized-clamping: %s (%s)", route, out["detail"])
        return out

    def grip(arm: dict[str, int]) -> float:
        return float(ctx.tool("robot.get_gripper", **arm).get("position", 0.0))

    def settle() -> None:
        try:
            ctx.tool("robot.wait_steps", steps=SETTLE_STEPS)
        except Exception:  # connectors without wait_steps
            pass

    def pose_of(p: np.ndarray, rot) -> dict[str, Any]:
        return {"position": _vec(p), "rotation": rot}

    def go(arm, p: np.ndarray, rot, what: str, tool: str = "robot.go_to_pose") -> str:
        try:
            why = _refusal(ctx.tool(tool, pose=pose_of(p, rot), **arm))
        except Exception as exc:
            why = str(exc) or type(exc).__name__
        return f"{what}: {why}" if why else ""

    def reachable(arm, p: np.ndarray, rot) -> bool:
        try:
            reply = ctx.tool("robot.solve_ik", pose=pose_of(p, rot), **arm)
        except Exception:
            return False
        return (
            isinstance(reply, dict)
            and reply.get("success") is not False
            and (reply.get("within_servo_tolerance") is not False)
        )

    out["giver_grip"] = grip(g)
    if out["giver_grip"] <= empty:
        return finish(
            "dropped", f"the giver's jaws read {out['giver_grip']:.2f}: nothing to hand over"
        )
    if object_obb is not None and present:
        turn = presentation_yaw(ctx, object_obb, giver_arm, receiver_arm)
        gp = _pose(ctx.tool("robot.get_ee_pose", **g))
        centre = np.array([float(object_obb["center"][k]) for k in "xyz"])
        for frac in PRESENT_FRACTIONS if abs(turn) >= 5.0 else ():
            y = turn * frac
            p, rot = centre + _rz(_xyz(gp) - centre, y), _yawed(gp["rotation"], y)
            if not reachable(g, p, rot):
                continue
            why = go(g, p, rot, "giver presentation turn")
            if why:
                notes.append(why)
                go(g, _xyz(gp), gp["rotation"], "giver back from the presentation turn")
                continue
            q = object_obb.get("orientation") or {"w": 1, "x": 0, "y": 0, "z": 0}
            object_obb = {**object_obb, "orientation": _yawed(q, y)}
            out["present_yaw_deg"] = float(y)
            notes.append(f"giver turned the object {y:+.0f} deg to face its jaws to the receiver")
            break
    if object_obb is not None:
        plan = plan_receiver_grasp(
            ctx, object_obb, giver_arm, receiver_arm, lambda arm, p, rot: reachable(arm, p, rot)
        )
        if plan["pose"] is None:
            return finish(
                "no_clearance",
                f"no receiver grasp on the far band clears the giver's fingertips ({plan['detail']}); nothing moved",
            )
        notes.append(plan["detail"])
        receiver_pose, approach_axis = plan["pose"], plan["approach"].tolist()
    if receiver_pose is None:
        raise ValueError("receiver_pose or object_obb is needed")
    target, rot0 = _xyz(receiver_pose), receiver_pose["rotation"]
    axis0 = np.asarray(approach_axis, float) if approach_axis is not None else _tool_z(rot0)
    axis0 = axis0 / max(np.linalg.norm(axis0), 1e-9)
    gp = _pose(ctx.tool("robot.get_ee_pose", **g))
    line = target - _xyz(gp)
    line[2] = 0.0
    line = line / max(np.linalg.norm(line), 1e-9)

    # (1) Reachability: the giver's hold and the receiver's pre-grasp and grasp all have IK
    # solutions; else the handover point moves along the line between the hands.
    shift, misses = None, {"giver": 0, "receiver": 0}
    for s in SHIFTS:
        if not reachable(g, _xyz(gp) + s * line, gp["rotation"]):
            misses["giver"] += 1
            continue
        if any(
            reachable(r, target + s * line - approach * _rz(axis0, y), _yawed(rot0, y))
            and reachable(r, target + s * line, _yawed(rot0, y))
            for y in YAWS_DEG
        ):
            shift = s
            break
        misses["receiver"] += 1
    if shift is None:
        return finish(
            "unreachable",
            f"no IK for both arms at the handover point or {len(SHIFTS) - 1} moves of it along the line "
            f"between the hands (giver missed {misses['giver']}, receiver {misses['receiver']}); nothing moved",
        )
    out["handover_shift_m"] = float(shift)
    if shift:
        why = go(g, _xyz(gp) + shift * line, gp["rotation"], "giver to the moved handover point")
        if why:
            return finish("unreachable", why)
        notes.append(f"handover point moved {shift * 1e3:+.0f} mm towards the receiver")
    target = target + shift * line

    # (2) P12-P14 with a clearance margin: each approach is predicted clear of the giver by
    # `margin`, and read clear again at the grasp before the receiver closes; else it backs off
    # and comes in along the next approach.
    closed = float(closed_grip) if closed_grip >= 0 else out["giver_grip"]
    need = margin + MODEL_GAP
    ctx.tool("robot.open_gripper", **r)
    tried, why_not, chosen = 0, [], None
    for yaw in YAWS_DEG:
        if tried >= MAX_APPROACHES:
            break
        rot, axis = _yawed(rot0, yaw), _rz(axis0, yaw)
        pre = target - approach * axis
        if not (reachable(r, pre, rot) and reachable(r, target, rot)):
            why_not.append(f"yaw {yaw:+.0f}: no IK")
            continue
        legs = [pose_of(pre, rot), pose_of(target, rot)]
        predicted, where = swept_clearance(ctx, int(receiver_arm), int(giver_arm), legs, closed)
        if math.isnan(predicted) and "pose waypoint 0" in where:
            # No IK along a straight line to the pre-grasp: predict that leg as a joint move.
            legs[0] = {**legs[0], "joint": True}
            predicted, where = swept_clearance(ctx, int(receiver_arm), int(giver_arm), legs, closed)
        if not predicted >= need:
            why_not.append(f"yaw {yaw:+.0f}: predicted {predicted * 1e3:.1f} mm ({where})")
            continue
        tried += 1
        why = go(r, pre, rot, "receiver pre-grasp") or go(
            r, target, rot, "receiver grasp", "robot.go_to_pose_cartesian"
        )
        if why:
            go(r, pre, rot, "receiver back-out")
            why_not.append(f"yaw {yaw:+.0f}: {why}")
            continue
        measured, where = swept_clearance(ctx, int(receiver_arm), int(giver_arm), None, closed)
        if not measured >= need:
            go(r, pre, rot, "receiver back-out", "robot.go_to_pose_cartesian")
            why_not.append(f"yaw {yaw:+.0f}: read {measured * 1e3:.1f} mm at the grasp ({where})")
            continue
        chosen = yaw
        out["min_clearance_m"] = float(min(predicted, measured))
        break
    if chosen is None:
        moved = any(": predicted " in w or ": read " in w for w in why_not)
        return finish(
            "no_clearance" if moved else "unreachable",
            f"no receiver approach kept {margin * 1e3:.0f} + {MODEL_GAP * 1e3:.0f} mm (capsules) from the giver and reached "
            f"({'; '.join(why_not)}); the giver still holds",
        )
    if why_not:
        notes.append("approaches skipped: " + "; ".join(why_not))
    out["approach_yaw_deg"] = float(chosen)
    axis, rot = _rz(axis0, chosen), _yawed(rot0, chosen)

    ctx.tool("robot.close_gripper", **r)
    settle()
    out["receiver_grip"] = grip(r)
    if out["receiver_grip"] <= empty:
        ctx.tool("robot.open_gripper", **r)
        go(r, target - approach * axis, rot, "receiver back-out")
        return finish(
            "receiver_missed",
            f"the receiver's jaws closed to {out['receiver_grip']:.2f}; the giver still holds",
        )
    # P15: only now the giver lets go and backs out along its own tool axis.
    ctx.tool("robot.open_gripper", **g)
    settle()
    gp = _pose(ctx.tool("robot.get_ee_pose", **g))
    go(g, _xyz(gp) - retreat * _tool_z(gp["rotation"]), gp["rotation"], "giver retreat")
    settle()
    out["receiver_grip"] = grip(r)
    if out["receiver_grip"] <= empty:
        return finish("dropped", "the receiver's jaws closed to empty after the giver let go")
    return finish(
        "handed_over",
        f"receiver holds (jaws {out['receiver_grip']:.2f}); the giver opened only after that",
    )
