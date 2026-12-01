# Adapted from ActivePusher (https://github.com/elpis-lab/ActivePusher, commit 2ea717b),
# models/physics.py (push_physics, sin_velocity_profile, progress_states), MIT, Copyright (c) 2025 Elpis Lab.
# Changes: numpy for one push instead of a torch batch; the learned residual network is replaced by a
# ridge-regression residual fitted online to the pushes this object has already received (and any
# history passed in); OMPL control planning replaced by a greedy one-push choice re-planned on the
# observed pose after every push (closed loop); a centred push (zero offset) no longer breaks
# contact on its first step; pushes run through the connector's robot.* tools.
"""Push a loose block into a target region: analytic push model + residual, closed loop on its observed pose."""

from __future__ import annotations

import logging
import math
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

logger = logging.getLogger(__name__)

FRICTION_C = 0.0187
"""ActivePusher's limit-surface constant c [m] of the quasi-static push model (Lynch et al.)."""

K_STEPS = 100
"""Integration steps of one push (ActivePusher's default)."""

SIDES = (0, 1, 2, 3)
"""Pushed face, as quarter turns of the push frame from the object's +x face."""

SIDE_OFFSETS = (-0.6, -0.3, 0.0, 0.3, 0.6)
"""Contact offsets along the pushed face, as a fraction of its half length."""

DISTANCES = (0.02, 0.04, 0.06, 0.09, 0.12)
"""Pusher travel past contact [m] the planner may choose from."""

RIDGE = 0.05
"""Ridge weight that pulls the residual toward zero while it has few pushes to learn from."""

EDGE_PADDING = 0.003
STANDOFF = 0.03
HOVER_CLEARANCE = 0.06
MIN_CONTACT_HEIGHT = 0.015
"""Lowest tool-centre height over the support [m] (a real YAM refuses under ~14 mm)."""

REACH_TOLERANCE = 0.012
"""How far the hand may end from a waypoint and still count [m] (servo timeouts stop ~1 cm short)."""

LOST_JUMP = 0.25
"""An observed jump larger than this between pushes [m] means the object was lost."""


class Output(TypedDict):
    route: str
    detail: str
    pushes: int
    final_xy_yaw: list[float]
    error_m: float
    history: list[dict[str, Any]]


def physics(side: int, offset: float, distance: float, half: tuple[float, float]) -> np.ndarray:
    """ActivePusher's push_physics for one push: the object's (dx, dy, dyaw) in its own frame."""
    rot = side * math.pi / 2.0
    size = (2.0 * half[0], 2.0 * half[1])
    y_c = offset * (size[1] if side % 2 == 0 else size[0]) / 2.0
    duration = 2.0
    t = np.linspace(0.0, duration, K_STEPS)
    dt = t[1] - t[0]
    v = (-(2.0 * distance / duration) / 2.0) * (np.cos(2.0 * math.pi * t / duration) - 1.0)
    cos_r, sin_r = math.cos(rot), math.sin(rot)
    size_x, size_y = (size[1], size[0]) if abs(cos_r) < 1e-3 else size
    x_c, c = size_x / 2.0, FRICTION_C
    denom = c**2 + x_c**2 + y_c**2
    vpx = -v
    vx = (c**2 + x_c**2) * vpx / denom
    vy = x_c * y_c * vpx / denom
    omega = (x_c * vy - y_c * vx) / c**2
    dx, dy, dth = vx * dt, vy * dt, omega * dt
    theta = np.cumsum(dth)
    dxl = np.cos(theta) * dx - np.sin(theta) * dy
    dyl = np.sin(theta) * dx + np.cos(theta) * dy
    p_y = np.sin(theta) * size_x / 2.0 + np.cos(theta) * np.sign(y_c) * size_y / 2.0 + np.cumsum(dyl)
    broken = np.cumsum(np.abs(p_y) <= abs(y_c)) > 1 if y_c != 0.0 else np.zeros(K_STEPS, bool)
    dxl[broken], dyl[broken], dth[broken] = 0.0, 0.0, 0.0
    xl, yl, th = float(dxl.sum()), float(dyl.sum()), float(dth.sum())
    return np.array([xl * cos_r - yl * sin_r, xl * sin_r + yl * cos_r, th])


def _features(side: int, offset: float, distance: float) -> np.ndarray:
    """Residual features in the push frame: travel, travel x offset, and a constant."""
    return np.array([distance, distance * offset, 1.0])


def _rot(a: float) -> np.ndarray:
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


class Residual:
    """Ridge regression of (observed - physics) in the push frame, per output (dx, dy, dyaw)."""

    def __init__(self, history: list[dict[str, Any]], ridge: float = RIDGE):
        self.rows = [(_features(h["side"], h["offset"], h["distance"]), np.asarray(h["residual"], float)) for h in history]
        self.ridge = ridge
        self.w = np.zeros((3, 3))
        self._fit()

    def _fit(self) -> None:
        if not self.rows:
            self.w = np.zeros((3, 3))
            return
        x = np.stack([r[0] for r in self.rows])
        y = np.stack([r[1] for r in self.rows])
        self.w = np.linalg.solve(x.T @ x + self.ridge * np.eye(3), x.T @ y)

    def add(self, side: int, offset: float, distance: float, residual: np.ndarray) -> None:
        self.rows.append((_features(side, offset, distance), residual))
        self._fit()

    def __call__(self, side: int, offset: float, distance: float) -> np.ndarray:
        return _features(side, offset, distance) @ self.w


def _to_push_frame(delta_obj: np.ndarray, side: int) -> np.ndarray:
    return np.array([*(_rot(-side * math.pi / 2.0) @ delta_obj[:2]), delta_obj[2]])


def _from_push_frame(delta_push: np.ndarray, side: int) -> np.ndarray:
    return np.array([*(_rot(side * math.pi / 2.0) @ delta_push[:2]), delta_push[2]])


def _yaw(q: Any) -> float:
    if isinstance(q, dict):
        w, x, y, z = (float(q[k]) for k in ("w", "x", "y", "z"))
    else:
        x, y, z, w = (float(v) for v in q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _observe(ctx: NodeContext, tool: str, args: dict[str, Any]) -> tuple[np.ndarray, float] | None:
    """(centre xyz, yaw) of the object from the locate tool's OBB, or None when it is not seen."""
    try:
        reply = ctx.tool(tool, **args)
    except Exception as exc:
        logger.info("push-to-region: locate failed (%s)", exc)
        return None
    obb = reply.get("obb", reply) if isinstance(reply, dict) else None
    if not obb or obb.get("center") is None:
        return None
    c = obb["center"]
    centre = np.array([float(v) for v in (c.values() if isinstance(c, dict) else c)][:3])
    return centre, _yaw(obb.get("orientation") or {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0})


def _in_region(xy: np.ndarray, centre: np.ndarray, half: np.ndarray) -> bool:
    return bool(np.all(np.abs(xy - centre) <= half))


def plan(
    xy: np.ndarray, yaw: float, half: tuple[float, float], goal: np.ndarray, residual: Residual | None,
    max_distance: float,
) -> tuple[float, tuple[int, float, float], np.ndarray]:
    """The single push whose predicted end (physics + residual) lands nearest the region centre."""
    best: tuple[float, tuple[int, float, float], np.ndarray] | None = None
    for side in SIDES:
        for off in SIDE_OFFSETS:
            for d in DISTANCES:
                if d > max_distance + 1e-9:
                    continue
                delta = physics(side, off, d, half)
                if residual is not None:
                    delta = delta + _from_push_frame(residual(side, off, d), side)
                end = xy + _rot(yaw) @ delta[:2]
                cost = float(np.linalg.norm(end - goal)) + 0.002 * abs(delta[2])
                if best is None or cost < best[0]:
                    best = (cost, (side, off, d), delta)
    assert best is not None
    return best


def _refusal(reply: Any) -> str:
    if not isinstance(reply, dict):
        return ""
    if reply.get("outcome") not in (None, "reached"):
        return f"{reply['outcome']}: {reply.get('reason', '')}".rstrip(": ")
    if reply.get("reached") is False or reply.get("success") is False:
        return str(reply.get("reason") or reply.get("message") or "the move reported failure")
    return ""


def _ee(ctx: NodeContext) -> np.ndarray:
    r = ctx.tool("robot.get_ee_pose")
    p = (r.get("pose", r) if isinstance(r, dict) else r)["position"]
    return np.array([float(p["x"]), float(p["y"]), float(p["z"])])


def run(
    ctx: NodeContext,
    region_center: list[float],
    region_half_extents: list[float],
    object_half_extents: list[float],
    locate_tool: str = "perception.locate_object",
    locate_args: dict[str, Any] | None = None,
    max_pushes: int = 6,
    max_distance: float = 0.12,
    use_residual: bool = True,
    history: list[dict[str, Any]] | None = None,
) -> Output:
    args = dict(locate_args or {})
    goal = np.array([float(v) for v in region_center[:2]])
    rhalf = np.array([float(v) for v in region_half_extents[:2]])
    half = (float(object_half_extents[0]), float(object_half_extents[1]))
    obj_h = 2.0 * float(object_half_extents[2])
    hist = [dict(h) for h in (history or [])]
    residual = Residual(hist) if use_residual else None
    out: Output = {"route": "lost_object", "detail": "", "pushes": 0, "final_xy_yaw": [], "error_m": -1.0, "history": hist}

    seen = _observe(ctx, locate_tool, args)
    if seen is None:
        out["detail"] = "the object is not seen"
        return out
    ctx.tool("robot.close_gripper")
    for i in range(int(max_pushes) + 1):
        centre, yaw = seen
        xy = centre[:2]
        out["final_xy_yaw"] = [float(xy[0]), float(xy[1]), float(yaw)]
        out["error_m"] = float(np.linalg.norm(xy - goal))
        if _in_region(xy, goal, rhalf):
            out["route"] = "in_region"
            out["detail"] = f"{i} pushes; centre {out['error_m'] * 1e3:.0f} mm from the region centre"
            return out
        if i == int(max_pushes):
            break
        _, (side, off, d), predicted = plan(xy, yaw, half, goal, residual, max_distance)
        # Contact: the pushed face at the chosen offset, the pusher moving along -x of the push frame.
        frame = yaw + side * math.pi / 2.0
        face = half[1] if side % 2 else half[0]
        along = half[0] if side % 2 else half[1]
        r = _rot(frame)
        direction = r @ np.array([-1.0, 0.0])
        bottom = centre[2] - obj_h / 2.0
        z = bottom + max(0.5 * obj_h, MIN_CONTACT_HEIGHT)
        contact_xy = xy + r @ np.array([face + EDGE_PADDING, off * along])
        lowered = np.array([*(contact_xy - direction * STANDOFF), z])
        hover = lowered + np.array([0.0, 0.0, HOVER_CLEARANCE])
        finish = np.array([*(contact_xy + direction * d), z])
        heading = math.degrees(math.atan2(direction[1], direction[0])) + 90.0
        try:
            fr = ctx.tool("robot.grasp_frame", close_heading_deg=heading)
            rotations = [fr[k] for k in ("rotation", "rotation_flipped") if isinstance(fr, dict) and fr.get(k)]
        except Exception as exc:
            logger.info("push-to-region: no grasp frame (%s)", exc)
            rotations = []
        rotations.append(ctx.tool("robot.get_ee_pose").get("pose", {}).get("rotation"))

        def move(tool: str, p: np.ndarray, rot: Any) -> str:
            try:
                why = _refusal(ctx.tool(tool, pose={"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])}, "rotation": rot}))
            except Exception as exc:
                why = str(exc)
            off_m = float(np.linalg.norm(_ee(ctx) - p))
            return "" if off_m <= REACH_TOLERANCE else (why or f"ended {off_m * 1e3:.0f} mm off")

        rot, why = None, "no rotation"
        for cand in [c for c in rotations if c]:
            up = _ee(ctx)
            if up[2] < hover[2]:
                up[2] = hover[2]
                move("robot.go_to_pose_cartesian", up, cand)
            why = move("robot.go_to_pose", hover, cand)
            if not why:
                rot = cand
                break
        if rot is None:
            out["route"] = "unreachable"
            out["detail"] = f"push {i + 1}: hover: {why}"
            return out
        why = move("robot.go_to_pose_cartesian", lowered, rot)
        if why:
            out["route"] = "unreachable"
            out["detail"] = f"push {i + 1}: descent: {why}"
            return out
        move("robot.go_to_pose_cartesian", finish, rot)
        end = _ee(ctx)
        move("robot.go_to_pose_cartesian", end + np.array([0.0, 0.0, HOVER_CLEARANCE]), rot)
        out["pushes"] = i + 1

        after = _observe(ctx, locate_tool, args)
        if after is None or float(np.linalg.norm(after[0][:2] - xy)) > LOST_JUMP or after[0][2] < centre[2] - 0.05:
            out["route"] = "lost_object"
            out["detail"] = f"after push {i + 1} the object is not seen where it can be"
            return out
        obs_world = after[0][:2] - xy
        dyaw = math.atan2(math.sin(after[1] - yaw), math.cos(after[1] - yaw))
        observed = np.array([*(_rot(-yaw) @ obs_world), dyaw])
        res = _to_push_frame(observed - physics(side, off, d, half), side)
        entry = {"side": side, "offset": off, "distance": d, "residual": [float(v) for v in res],
                 "predicted_err_m": float(np.linalg.norm(_rot(yaw) @ (observed[:2] - predicted[:2])))}
        hist.append(entry)
        if residual is not None:
            residual.add(side, off, d, res)
        logger.info("push-to-region: push %d side=%d off=%.1f d=%.3f pred_err=%.1f mm", i + 1, side, off, d, entry["predicted_err_m"] * 1e3)
        seen = after
    out["route"] = "max_pushes"
    out["detail"] = f"{out['pushes']} pushes; centre still {out['error_m'] * 1e3:.0f} mm from the region centre"
    return out
