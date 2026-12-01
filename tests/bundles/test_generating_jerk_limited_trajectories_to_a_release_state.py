"""generating-jerk-limited-trajectories-to-a-release-state: Ruckig plans to rest and to a release state."""

from __future__ import annotations

import numpy as np
import pytest
from gap.testing import FakeContext

pytest.importorskip("ruckig")

BUNDLE = "generating-jerk-limited-trajectories-to-a-release-state"


@pytest.fixture(scope="module")
def jt(skills_registry):
    b = skills_registry.get(BUNDLE)
    assert b.kind == "skill"
    return b.canonical_scripts["jerk_limited_trajectory"].module


def ctx(start=(0.0,) * 6, calls=None):
    def execute(**kw):
        if calls is not None:
            calls.append(kw)
        return {"status": "ok", "max_tracking_error_rad": 0.01}

    return FakeContext(
        {
            "robot.get_observation": lambda **_: {
                "arms": [{"joint_state": {"positions": list(start)}}]
            },
            "robot.execute_trajectory": execute,
        }
    )


def test_rest_to_rest_respects_limits(jt):
    target = [0.5, -0.3, 0.4, 0.2, 0.0, -0.6]
    out = jt.run(ctx(), target_joints=target, speed_fraction=0.25)
    assert out["route"] == "planned" and out["duration_s"] > 0
    w = np.array(out["tracks"]["0"])
    assert w[0] == pytest.approx([0.0] * 6, abs=1e-6) and w[-1] == pytest.approx(target, abs=1e-6)
    caps = np.array(jt.MAX_VELOCITY) * 0.25
    assert np.all(np.array(out["peak_velocity"]) <= caps + 1e-6)
    v = np.diff(w, axis=0) / jt.CONTROL_DT
    assert np.all(np.abs(v) <= caps * 1.05)


def test_release_state_arrives_moving(jt):
    out = jt.run(
        ctx(),
        target_joints=[0.4, 0.4, 0.0, 0.0, 0.0, 0.0],
        target_velocity=[0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        speed_fraction=1.0,
    )
    assert out["route"] == "planned"
    caps = [6.0] * 3 + [18.0] * 3
    _, _, pos, vel = jt.plan(
        [0.0] * 6,
        [0.4, 0.4, 0, 0, 0, 0],
        [0, 1.0, 0, 0, 0, 0],
        None,
        caps,
        [15.0] * 3 + [40.0] * 3,
        [150.0] * 3 + [400.0] * 3,
    )
    assert vel[-1][1] == pytest.approx(1.0, abs=1e-6) and pos[-1][1] == pytest.approx(0.4, abs=1e-6)


def test_release_velocity_over_cap_refused(jt):
    out = jt.run(
        ctx(), target_joints=[0.4] * 6, target_velocity=[2.0, 0, 0, 0, 0, 0], speed_fraction=0.25
    )
    assert out["route"] == "not_feasible" and "joints [1]" in out["detail"]


def test_execute_streams_at_control_dt(jt):
    calls = []
    out = jt.run(ctx(calls=calls), target_joints=[0.2] * 6, execute=True)
    assert out["route"] == "executed" and calls[0]["waypoint_dt_s"] == jt.CONTROL_DT
    assert len(calls[0]["trajectory"]["waypoints"]) == out["waypoints"]


def test_faster_with_higher_fraction(jt):
    slow = jt.run(ctx(), target_joints=[1.0] * 6, speed_fraction=0.25)["duration_s"]
    fast = jt.run(ctx(), target_joints=[1.0] * 6, speed_fraction=1.0)["duration_s"]
    assert fast < slow
