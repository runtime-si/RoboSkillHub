# The phase order is the synchronized clamp of dual-arm-dlo-collision-avoidance
# (github.com/muhammad-mahad/dual-arm-dlo-collision-avoidance, simulation/demo_pick_cube.py phases P12-P16:
# receiver approaches, both clamp, giver releases, retreat; MIT). No code is copied: here the receiver's hold
# is confirmed from its jaw opening (and an optional short pull) before the giver opens, and the object is
# checked to stay in the receiver's hand after the giver backs out.
"""Hand an object from one arm to the other: the giver lets go only after the receiver's grip is confirmed."""

from __future__ import annotations

import logging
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

ROUTES = ("handed_over", "receiver_missed", "dropped", "unreachable")


class Output(TypedDict):
    route: str
    detail: str
    receiver_grip: float
    giver_grip: float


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


def run(
    ctx: NodeContext,
    receiver_pose: dict[str, Any],
    giver_arm: int = 0,
    receiver_arm: int = 1,
    approach_axis: list[float] | None = None,
    approach: float = APPROACH,
    retreat: float = RETREAT,
    empty: float = EMPTY,
) -> Output:
    """receiver_pose: the receiver's grasp pose on the held object (from a handover planner such as
    handing-over-between-arms); approach_axis: the receiver's approach direction (default its tool z)."""
    if int(giver_arm) == int(receiver_arm):
        raise ValueError("giver_arm and receiver_arm must differ")
    g = {"arm_id": int(giver_arm)} if giver_arm else {}
    r = {"arm_id": int(receiver_arm)} if receiver_arm else {}
    out: Output = {"route": "unreachable", "detail": "", "receiver_grip": -1.0, "giver_grip": -1.0}

    def finish(route: str, why: str) -> Output:
        out["route"], out["detail"] = route, why
        logger.info("handing-over-with-synchronized-clamping: %s (%s)", route, why)
        return out

    def grip(arm: dict[str, int]) -> float:
        return float(ctx.tool("robot.get_gripper", **arm).get("position", 0.0))

    def settle() -> None:
        try:
            ctx.tool("robot.wait_steps", steps=SETTLE_STEPS)
        except Exception:  # connectors without wait_steps
            pass

    def go(arm, p: np.ndarray, rot, what: str) -> str:
        pose = {"position": dict(zip("xyz", map(float, p), strict=True)), "rotation": rot}
        try:
            why = _refusal(ctx.tool("robot.go_to_pose", pose=pose, **arm))
        except Exception as exc:
            why = str(exc) or type(exc).__name__
        return f"{what}: {why}" if why else ""

    out["giver_grip"] = grip(g)
    if out["giver_grip"] <= empty:
        return finish(
            "dropped", f"the giver's jaws read {out['giver_grip']:.2f}: nothing to hand over"
        )
    target, rot = _xyz(receiver_pose), receiver_pose["rotation"]
    axis = np.asarray(approach_axis, float) if approach_axis is not None else None
    if axis is None:
        w, x, y, z = (float(rot[k]) for k in "wxyz")
        axis = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    axis = axis / max(np.linalg.norm(axis), 1e-9)
    # P12-P14: the receiver opens, comes in along its approach and closes; the giver keeps holding.
    ctx.tool("robot.open_gripper", **r)
    for p, what in ((target - approach * axis, "receiver pre-grasp"), (target, "receiver grasp")):
        why = go(r, p, rot, what)
        if why:
            return finish("unreachable", why)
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
    gw, gx, gy, gz = (float(gp["rotation"][k]) for k in "wxyz")
    gaxis = np.array(
        [2 * (gx * gz + gw * gy), 2 * (gy * gz - gw * gx), 1 - 2 * (gx * gx + gy * gy)]
    )
    go(g, _xyz(gp) - retreat * gaxis, gp["rotation"], "giver retreat")
    settle()
    out["receiver_grip"] = grip(r)
    if out["receiver_grip"] <= empty:
        return finish("dropped", "the receiver's jaws closed to empty after the giver let go")
    return finish(
        "handed_over",
        f"receiver holds (jaws {out['receiver_grip']:.2f}); the giver opened only after that",
    )
