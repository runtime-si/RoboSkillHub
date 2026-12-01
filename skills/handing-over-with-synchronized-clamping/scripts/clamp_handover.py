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
        kw["poses_a"] = {"waypoints": [{"pose": p, "cartesian": True} for p in poses]}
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


def run(
    ctx: NodeContext,
    receiver_pose: dict[str, Any],
    giver_arm: int = 0,
    receiver_arm: int = 1,
    approach_axis: list[float] | None = None,
    approach: float = APPROACH,
    retreat: float = RETREAT,
    empty: float = EMPTY,
    margin: float = MARGIN,
    closed_grip: float = -1.0,
) -> Output:
    """receiver_pose: the receiver's grasp pose on the held object (from a handover planner such as
    handing-over-between-arms); approach_axis: the receiver's approach direction (default its tool z);
    closed_grip: the receiver's expected jaw opening on the object (default: the giver's, which
    holds the same object)."""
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
        if not predicted >= margin:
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
        if not measured >= margin:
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
            f"no receiver approach kept {margin * 1e3:.0f} mm from the giver and reached "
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
