# Uses Ruckig Community Version (https://github.com/pantor/ruckig) @ 4b30fdc,
# MIT License, Copyright (c) 2021 Lars Berscheid; the offline calculate() /
# Trajectory.at_time() pattern follows its examples/02_position_offline.py.
# Changes: wrapped as a hub skill - the start state is read from
# robot.get_observation, the limits default to the YAM high-speed draft's
# per-joint caps scaled by speed_fraction, the trajectory is sampled at the
# control period into a waypoint list and a joint-stream tracks form, and it is
# optionally run with robot.execute_trajectory.
"""Time-optimal, jerk-limited joint trajectory from the arm's current state to a target state (position, and a velocity / acceleration to arrive with, such as a release state)."""

from __future__ import annotations

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

logger = logging.getLogger(__name__)

MAX_VELOCITY = (6.0, 6.0, 6.0, 18.0, 18.0, 18.0)
"""Per-joint speed caps at speed_fraction 1 [rad/s]: the YAM high-speed draft
(joints 1-3 at 6, joints 4-6 at 18). The station today streams at 0.25 rad/s by
default and at most 1.5, so speed_fraction 0.25 = the station's fastest for joints 1-3."""

MAX_ACCELERATION = (15.0, 15.0, 15.0, 40.0, 40.0, 40.0)
"""Per-joint acceleration caps [rad/s^2] (the same draft); scaled by speed_fraction too."""

MAX_JERK = (150.0, 150.0, 150.0, 400.0, 400.0, 400.0)
"""Per-joint jerk caps [rad/s^3]: ten times the acceleration caps, an assumption -
no YAM jerk figure is published. Scaled by speed_fraction."""

CONTROL_DT = 0.02
"""Sampling period of the output [s]."""


class Output(TypedDict):
    route: str
    detail: str
    duration_s: float
    waypoints: int
    trajectory: dict
    tracks: dict
    peak_velocity: list[float]


def _vec(v: Any, n: int, name: str) -> list[float]:
    if v is None:
        return [0.0] * n
    if isinstance(v, dict):
        v = v.get("positions", v.get("values"))
    a = [float(x) for x in np.atleast_1d(np.asarray(v, dtype=float))]
    if len(a) == 1:
        a = a * n
    if len(a) < n:
        raise ValueError(f"{name} has {len(a)} values for {n} joints")
    return a[:n]


def plan(
    start: list[float],
    target: list[float],
    target_velocity: list[float] | None,
    target_acceleration: list[float] | None,
    max_velocity: list[float],
    max_acceleration: list[float],
    max_jerk: list[float],
    start_velocity: list[float] | None = None,
    dt: float = CONTROL_DT,
) -> tuple[str, float, np.ndarray, np.ndarray]:
    """Ruckig offline solve. Returns (result name, duration, sampled positions, sampled velocities)."""
    from ruckig import InputParameter, Result, Ruckig, Trajectory

    n = len(target)
    inp = InputParameter(n)
    inp.current_position = list(start)
    inp.current_velocity = _vec(start_velocity, n, "start_velocity")
    inp.current_acceleration = [0.0] * n
    inp.target_position = list(target)
    inp.target_velocity = _vec(target_velocity, n, "target_velocity")
    inp.target_acceleration = _vec(target_acceleration, n, "target_acceleration")
    inp.max_velocity = list(max_velocity)
    inp.max_acceleration = list(max_acceleration)
    inp.max_jerk = list(max_jerk)
    traj = Trajectory(n)
    result = Ruckig(n).calculate(inp, traj)
    if result not in (Result.Working, Result.Finished):
        return result.name, 0.0, np.zeros((0, n)), np.zeros((0, n))
    times = np.arange(0.0, traj.duration, dt).tolist() + [traj.duration]
    states = [traj.at_time(t) for t in times]
    return (
        result.name,
        float(traj.duration),
        np.array([s[0] for s in states]),
        np.array([s[1] for s in states]),
    )


def run(
    ctx: NodeContext,
    target_joints: list[float],
    target_velocity: list[float] | None = None,
    target_acceleration: list[float] | None = None,
    start_joints: list[float] | None = None,
    speed_fraction: float = 0.25,
    max_velocity: list[float] | None = None,
    max_acceleration: list[float] | None = None,
    max_jerk: list[float] | None = None,
    control_dt: float = CONTROL_DT,
    execute: bool = False,
    arm_id: int = 0,
) -> Output:
    out: Output = {
        "route": "not_feasible",
        "detail": "",
        "duration_s": 0.0,
        "waypoints": 0,
        "trajectory": {"waypoints": []},
        "tracks": {},
        "peak_velocity": [],
    }
    target = _vec(
        target_joints,
        len(target_joints if not isinstance(target_joints, dict) else target_joints["positions"]),
        "target_joints",
    )
    n = len(target)
    if start_joints is None:
        arms = (ctx.tool("robot.get_observation") or {}).get("arms") or []
        if arm_id >= len(arms):
            out["detail"] = f"no joint reading for arm {arm_id}"
            return out
        start_joints = arms[arm_id].get("joint_state")
    start = _vec(start_joints, n, "start_joints")
    f = float(speed_fraction)
    vmax = (
        _vec(max_velocity, n, "max_velocity")
        if max_velocity is not None
        else [v * f for v in MAX_VELOCITY[:n]]
    )
    amax = (
        _vec(max_acceleration, n, "max_acceleration")
        if max_acceleration is not None
        else [a * f for a in MAX_ACCELERATION[:n]]
    )
    jmax = _vec(max_jerk, n, "max_jerk") if max_jerk is not None else [j * f for j in MAX_JERK[:n]]
    tv = _vec(target_velocity, n, "target_velocity")
    over = [i for i in range(n) if abs(tv[i]) > vmax[i] + 1e-9]
    if over:
        out["detail"] = (
            f"target velocity over the cap on joints {[i + 1 for i in over]}: {tv} vs {vmax}"
        )
        return out
    try:
        result, duration, pos, vel = plan(
            start, target, tv, target_acceleration, vmax, amax, jmax, dt=control_dt
        )
    except Exception as exc:
        out["detail"] = f"ruckig: {exc}"
        return out
    if not len(pos):
        out["detail"] = f"ruckig: {result}"
        return out
    waypoints = [[round(float(x), 6) for x in row] for row in pos]
    out.update(
        route="planned",
        detail=f"{duration:.3f} s, {len(waypoints)} waypoints at {control_dt * 1e3:.0f} ms",
        duration_s=round(duration, 4),
        waypoints=len(waypoints),
        trajectory={"waypoints": [{"positions": w} for w in waypoints], "dt": control_dt},
        tracks={str(int(arm_id)): waypoints},
        peak_velocity=[round(float(v), 3) for v in np.max(np.abs(vel), axis=0)],
    )
    if execute:
        reply = ctx.tool(
            "robot.execute_trajectory",
            trajectory={"waypoints": out["trajectory"]["waypoints"]},
            waypoint_dt_s=control_dt,
            arm_id=int(arm_id),
        )
        out["route"] = "executed"
        if isinstance(reply, dict) and reply.get("max_tracking_error_rad") is not None:
            out["detail"] += f"; max tracking error {reply['max_tracking_error_rad']} rad"
    return out
