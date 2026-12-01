# Adapted from skr3178/aic (https://github.com/skr3178/aic, commit 0ac5c5d2b16f),
# aic_example_policies/aic_example_policies/ros/PerceptionInsertSFPDrive.py and PerceptionInsert.py,
# Apache-2.0. Kept: estimate the port from the camera, freeze the target once converged, approach to a
# safe height over it, descend along the port axis, reject estimates that jump (the sanity gate), and treat
# a stop above the seat as a mechanical block. Changed: the YOLO / DualPoseNet port estimate is replaced by
# a depth hole map (locating-a-hole-lattice-by-wide-search's), the F/T force stop by the hub's stop-on-contact
# push (inserting-a-peg-with-pose-refinement), the per-step frozen target by a gate that re-observes the
# target every step and re-aligns when it is not held, and the ROS / UR5e plumbing by robot.* tools.
"""Insert a held plug / peg / pen into a hole whose pose comes from the wrist camera, descending only while the
perception gate holds: the target is re-observed and within tolerance of the locked one."""

from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

logger = logging.getLogger(__name__)

STANDOFF = 0.06
"""Tip height over the mouth where the target is locked [m]: high enough that the held object hides little of
the hole in a wrist camera (a 16.5 mm pen held 60-100 mm under the camera hides its own width), close enough
that a 1 mm cell is a few pixels on a D405."""

SEARCH_RADIUS = 0.012
"""How far from the prior the hole may be found [m]: the 8 mm worst prior error of the pens holder plus a
hole's radius margin; locating-a-hole-lattice-by-wide-search handles a whole pitch off."""

LOCK_VIEWS = 3
"""Consecutive estimates that must agree before the target is locked (the source's PORT_FILTER warm-up)."""

LOCK_SPREAD = 0.0015
"""Largest spread [m] of those estimates round their median for a lock: three times the 0.5 mm grid
refinement, under the 1.7 mm clearance of a 16.5 mm pen in an 18.2 mm hole."""

GATE_TOL = 0.002
"""A re-observed target this far [m] from the lock, or a tip this far off it, fails the gate: the hub's
inserting-a-held-peg-top-down lateral tolerance cap, about the radial clearance of a pen in its hole."""

GATE_STEP = 0.01
"""Descent per gated step [m]."""

BLIND_HEIGHT = 0.012
"""Tip height over the mouth below which the held object covers the hole in the wrist view [m]: the gate ends
there and the stop-on-contact push takes over (the source's descent is blind under its frozen target too)."""

MISS_LIMIT = 2
"""Gated steps in a row without a re-observation before the hand backs up to the standoff and looks again."""

MAX_REALIGN = 3
"""Re-alignments (gate failures, losses, blocks at the mouth) before target_lost / blocked_above_seat."""

MIN_SCORE = 0.25
"""Least hole score (ring face fraction - disc face fraction) for a hole: locate_lattice's match_score."""

PLATEAU = 0.05
"""Score margin under the best that still counts as the hole's plateau in estimate_mouth."""

ENTER_DEPTH = 0.004
"""How far past the mouth the tip must get to count as entered [m] (inserting-a-held-peg-top-down)."""

FINGER_CLEAR = 0.015
"""Least distance the tool centre keeps over the mouth [m] (linear_4310 fingertips 10.2 mm + 5 mm)."""

RETREAT = 0.04
"""Back-out along the axis after the release [m]."""

SIBLINGS = {
    "lattice": ("locating-a-hole-lattice-by-wide-search", "scripts/locate_lattice.py"),
    "peg": ("inserting-a-held-peg-top-down", "scripts/insert_held_peg.py"),
    "push": ("inserting-a-peg-with-pose-refinement", "scripts/push_insert.py"),
    "views": ("correcting-insertion-offset-from-port-opening", "scripts/correct_offset.py"),
    "reach": ("verifying-grasps", "scripts/verify_reach.py"),
}
_MODULES: dict[str, Any] = {}


def sibling(key: str) -> Any:
    """A hub skill's script installed beside this one or under a GAP_SKILLS_PATH root."""
    if key in _MODULES:
        return _MODULES[key]
    skill, script = SIBLINGS[key]
    roots = [Path(__file__).resolve().parents[2]]
    roots += [Path(p) for p in os.environ.get("GAP_SKILLS_PATH", "").split(os.pathsep) if p]
    for root in roots:
        for path in (root / skill / script, root / "skills" / skill / script):
            if path.is_file():
                spec = importlib.util.spec_from_file_location(f"_gated_{key}", path)
                if spec is None or spec.loader is None:
                    continue
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                _MODULES[key] = module
                return module
    raise RuntimeError(f"{skill} is not installed beside this skill")


class Output(TypedDict):
    route: str
    detail: str
    stage: str
    locked: dict[str, float]
    prior_error: float
    views: int
    realigns: int
    gate_fails: int
    contact_depth: float
    shortfall: float
    released: bool
    elapsed_s: float


def _parsed(value: Any) -> dict[str, Any]:
    return json.loads(value) if isinstance(value, str) else dict(value)


def _vec(v: np.ndarray) -> dict[str, float]:
    return {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}


def hole_radius_for_map(width: float, shape: str) -> float:
    """The radius hole_map should look for: its disc (0.75 r) must lie inside the hole and its ring (from
    1.25 r) outside it. A square of side w has its corners at w / sqrt(2): r = 1.15 x w / 2 puts the ring just
    past them and the disc at 0.86 x w / 2."""
    return 0.5 * width * (1.15 if shape == "square" else 1.0)


def estimate_mouth(
    points: np.ndarray,
    dark: np.ndarray,
    prior: np.ndarray,
    face_z: float,
    radius: float,
    search: float,
    min_score: float = MIN_SCORE,
    cell: float = 0.001,
) -> tuple[np.ndarray, float] | None:
    """The hole centre nearest the best score within ``search`` of ``prior`` (world xy at the face height),
    and its score; None when nothing scores ``min_score``. Sub-cell: centroid of the cells within
    ``PLATEAU`` of the best score and within the disc radius of the peak (a round hole's score is flat over
    the offsets that keep the disc inside the hole and the ring outside it, so the first peak cell sits on
    the plateau's edge)."""
    span = search + 1.25 * radius + 0.006
    lo = prior[:2] - span
    n = int(math.ceil(2 * span / cell)) + 1
    score, _ = sibling("lattice").hole_map(points, dark, face_z, lo, (n, n), radius, cell)
    yy, xx = np.mgrid[0:n, 0:n]
    centre = lo + (np.stack([xx, yy], -1) + 0.5) * cell
    inside = np.linalg.norm(centre - prior[:2], axis=-1) <= search
    s = np.where(inside & np.isfinite(score), score, -np.inf)
    k = int(np.argmax(s))
    i, j = divmod(k, n)
    best = float(s[i, j])
    if not np.isfinite(best) or best < min_score:
        return None
    top = (s >= best - PLATEAU) & (np.linalg.norm(centre - centre[i, j], axis=-1) <= 0.75 * radius)
    xy = centre[top].mean(axis=0)
    return np.array([xy[0], xy[1], face_z]), best


def gate(
    seen: np.ndarray | None, locked: np.ndarray, tip: np.ndarray, tol: float
) -> tuple[str, float]:
    """The perception gate: ``hold`` when the target was re-observed within ``tol`` of the lock and the tip is
    within ``tol`` of it across the axis; ``unseen``, ``moved`` (the re-observation is off: the lock or the
    hole moved) or ``off_axis`` (the arm is not over the lock) otherwise. Also the lateral distance read."""
    if seen is None:
        return "unseen", -1.0
    d_seen = float(np.linalg.norm((seen - locked)[:2]))
    if d_seen > tol:
        return "moved", d_seen
    d_tip = float(np.linalg.norm((tip - locked)[:2]))
    if d_tip > tol:
        return "off_axis", d_tip
    return "hold", d_tip


def lock_target(estimates: list[np.ndarray], n: int, spread: float) -> np.ndarray | None:
    """The median of the last ``n`` estimates when all lie within ``spread`` of it, else None."""
    if len(estimates) < n:
        return None
    last = np.asarray(estimates[-n:])
    med = np.median(last, axis=0)
    if float(np.max(np.linalg.norm((last - med)[:, :2], axis=1))) > spread:
        return None
    return med


def run(
    ctx: NodeContext,
    held: dict[str, Any] | str,
    hole: dict[str, Any] | str,
    peg: dict[str, Any] | str | None = None,
    hole_shape: str = "round",
    insert_depth: float | None = None,
    standoff: float = STANDOFF,
    search_radius: float = SEARCH_RADIUS,
    lock_views: int = LOCK_VIEWS,
    lock_spread: float = LOCK_SPREAD,
    gate_tol: float = GATE_TOL,
    gate_step: float = GATE_STEP,
    blind_height: float = BLIND_HEIGHT,
    max_realign: int = MAX_REALIGN,
    min_score: float = MIN_SCORE,
    enter_depth: float = ENTER_DEPTH,
    finger_clear: float = FINGER_CLEAR,
    camera: str | None = None,
    release: bool = True,
    retreat: float = RETREAT,
    check_reach: bool = True,
    arm_id: int | None = None,
) -> Output:
    t0 = time.monotonic()
    pegmod = sibling("peg")
    held, hole = _parsed(held), _parsed(hole)
    peg = _parsed(peg) if peg is not None else None
    if arm_id is None:
        arm_id = 1 if str(held.get("arm", "right")).lower().startswith("r") else 0
    kw_arm: dict[str, Any] = {"arm_id": int(arm_id)} if int(arm_id) else {}
    Tm = pegmod.matrix(hole["T_world_mouth"])
    axis = Tm[:3, 2] / np.linalg.norm(Tm[:3, 2])
    prior = Tm[:3, 3].copy()
    width = float(hole["diameter_m"])
    radius = hole_radius_for_map(width, str(hole.get("shape", hole_shape)))
    tip_T = pegmod.tip_in_tcp_from_held(held, peg)
    room = max(0.0, float(np.linalg.norm(tip_T[:3, 3])) - float(finger_clear))
    hole_depth = float(hole.get("depth_m") or 0.02)
    target = float(insert_depth) if insert_depth is not None else hole_depth - 0.002
    target = max(float(enter_depth), min(target, room))

    out: Output = {
        "route": "target_lost",
        "detail": "",
        "stage": "lock",
        "locked": _vec(prior),
        "prior_error": -1.0,
        "views": 0,
        "realigns": 0,
        "gate_fails": 0,
        "contact_depth": -1.0,
        "shortfall": 0.0,
        "released": False,
        "elapsed_s": 0.0,
    }

    def finish(route: str, detail: str) -> Output:
        out["route"], out["detail"] = route, detail
        out["elapsed_s"] = round(time.monotonic() - t0, 2)
        logger.info("inserting-a-cable-plug-by-perception-gated-descent: %s at %s (%s)", route,
                    out["stage"], detail)  # fmt: skip
        return out

    if float(axis @ np.array([0.0, 0.0, -1.0])) < math.cos(math.radians(30.0)):
        return finish("unreachable", "the hole's axis is more than 30 deg off straight down")

    def hand() -> np.ndarray | None:
        try:
            return pegmod.matrix(ctx.tool("robot.get_ee_pose", **kw_arm))
        except Exception as exc:
            logger.info("gated insert: no pose reading (%s)", exc)
            return None

    def move(T: np.ndarray) -> str:
        try:
            return pegmod._refusal(ctx.tool("robot.go_to_pose", pose=pegmod.pose_of(T), **kw_arm))
        except Exception as exc:
            return str(exc) or "refused"

    H0 = hand()
    if H0 is None:
        return finish("unreachable", "the hand's pose could not be read")
    R_hand = H0[:3, :3]

    def hand_for_tip(p: np.ndarray) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = R_hand
        T[:3, 3] = p - R_hand @ tip_T[:3, 3]
        return T

    def tip_now() -> np.ndarray | None:
        H = hand()
        return None if H is None else (H @ tip_T)[:3, 3]

    def observe(around: np.ndarray) -> np.ndarray | None:
        try:
            views = sibling("views")._views(
                ctx.tool("robot.get_observation"), [camera] if camera else None
            )
        except Exception as exc:
            logger.info("gated insert: no observation (%s)", exc)
            return None
        if camera is None:
            side = "right" if int(arm_id) else "left"
            views = {k: v for k, v in views.items() if "wrist" in k and side in k} or {
                k: v for k, v in views.items() if "wrist" in k
            }
        out["views"] += 1
        for v in views.values():
            pts = pegmod.cloud(v)
            if pts is None:
                continue
            rgb = v.get("rgb")
            dark = np.zeros(len(pts), dtype=bool)
            if rgb is not None and v.get("depth") is not None:
                d = np.asarray(v["depth"], dtype=float)
                d = d[..., 0] if d.ndim == 3 else d
                mask = np.isfinite(d) & (d > 0.0)
                img = np.asarray(rgb)
                if img.shape[:2] == d.shape:
                    dark = img[mask].reshape(len(pts), -1).max(axis=-1) < 60
            got = estimate_mouth(
                pts, dark, around, float(prior[2]), radius, search_radius, min_score
            )
            if got is not None:
                return got[0]
        return None

    def look_and_lock(around: np.ndarray) -> np.ndarray | None:
        estimates: list[np.ndarray] = []
        for _ in range(3 * int(lock_views)):
            if move(hand_for_tip(around - axis * float(standoff))):
                return None
            seen = observe(around)
            if seen is None:
                continue
            estimates.append(seen)
            around = np.array([seen[0], seen[1], prior[2]])
            locked = lock_target(estimates, int(lock_views), float(lock_spread))
            if locked is not None:
                return locked
        return None

    # 1. Lock: look from the standoff until lock_views estimates agree (the source's warm-up + freeze).
    locked = look_and_lock(prior)
    if locked is None:
        return finish("target_lost", f"no {lock_views} agreeing hole estimates within "
                      f"{search_radius * 1e3:.0f} mm of the prior in {out['views']} view(s)")  # fmt: skip
    out["locked"] = _vec(locked)
    out["prior_error"] = float(np.linalg.norm((locked - prior)[:2]))

    attempts = 0
    while True:
        # 2. Gated descent: step down along the axis only while the gate holds.
        out["stage"] = "descend"
        h, misses = float(standoff), 0
        while h - float(gate_step) >= float(blind_height) - 1e-9:
            if move(hand_for_tip(locked - axis * (h - float(gate_step)))):
                return finish(
                    "unreachable", f"gated step to {(h - gate_step) * 1e3:.0f} mm refused"
                )
            tip = tip_now()
            if tip is None:
                return finish("unreachable", "the hand's pose could not be read")
            state, dist = gate(observe(locked), locked, tip, float(gate_tol))
            if state == "hold":
                h -= float(gate_step)
                misses = 0
                continue
            out["gate_fails"] += 1
            if state == "unseen":
                misses += 1
                if misses < MISS_LIMIT:
                    h -= float(gate_step)
                    continue
            out["realigns"] += 1
            if out["realigns"] > int(max_realign):
                return finish("target_lost", f"gate failed ({state}, {dist * 1e3:.1f} mm) after "
                              f"{max_realign} re-alignments")  # fmt: skip
            if state == "off_axis":
                continue
            again = look_and_lock(locked)
            if again is None:
                return finish("target_lost", f"re-alignment after '{state}' found no stable hole")
            locked, h, misses = again, float(standoff), 0
            out["locked"] = _vec(locked)

        # 3. Under the blind height: stop-on-contact push along the axis to the target depth.
        out["stage"] = "push"
        start = hand_for_tip(locked - axis * float(blind_height))
        push = sibling("push").run(
            ctx,
            hole_centre=_vec(locked),
            hole_axis=_vec(axis),
            peg_in_tcp=pegmod.pose_of(tip_T),
            pre_insert_pose=pegmod.pose_of(start),
            insert_depth=float(target),
            min_depth=float(enter_depth),
            finger_clear=float(finger_clear),
            back_off=False,
            check_reach=check_reach,
            arm_id=int(arm_id),
        )
        if push["route"] == "unreachable":
            return finish("unreachable", f"push: {push.get('detail', '')}")
        H = hand()
        if H is None:
            return finish("unreachable", "the hand's pose could not be read")
        out["contact_depth"] = float(((H @ tip_T)[:3, 3] - locked) @ axis)
        goal = hand_for_tip(locked + axis * float(target))
        reach = sibling("reach").run(
            ctx,
            commanded=pegmod.pose_of(goal),
            observed=pegmod.pose_of(H),
            target_obb={"extent": {"x": width, "y": width, "z": width}},
            approach_start=pegmod.pose_of(start),
            shortfall_min_m=0.002,
        )
        out["shortfall"] = max(0.0, -float(reach.get("shortfall_m", 0.0)))
        if out["contact_depth"] >= float(enter_depth):
            break
        attempts += 1
        out["realigns"] += 1
        move(start)
        if out["realigns"] > int(max_realign):
            return finish(
                "blocked_above_seat",
                f"the tip stopped {-out['contact_depth'] * 1e3:.1f} mm "
                f"{'over' if out['contact_depth'] < 0 else 'into'} the mouth, short by "
                f"{out['shortfall'] * 1e3:.1f} mm, after {attempts} gated descent(s)",
            )
        again = look_and_lock(locked)
        if again is None:
            return finish(
                "target_lost", "blocked at the mouth, and the re-look found no stable hole"
            )
        locked = again
        out["locked"] = _vec(locked)

    out["stage"] = "release"
    if release:
        try:
            ctx.tool("robot.open_gripper", **kw_arm)
            out["released"] = True
        except Exception as exc:
            logger.info("gated insert: open failed (%s)", exc)
        back = H.copy()
        back[:3, 3] -= axis * float(retreat)
        move(back)
    return finish(
        "inserted",
        f"tip {out['contact_depth'] * 1e3:.1f} mm past the mouth (target {target * 1e3:.1f} mm), lock "
        f"{out['prior_error'] * 1e3:.1f} mm from the prior, {out['realigns']} re-alignment(s), "
        f"{out['gate_fails']} gate failure(s)",
    )
