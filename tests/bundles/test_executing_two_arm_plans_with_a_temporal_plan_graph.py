"""executing-two-arm-plans-with-a-temporal-plan-graph with a fake two-arm robot."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest
from gap.testing import FakeContext
from gap_core.errors import ToolError

Z = [0.0] * 6


@pytest.fixture(scope="module")
def tpg(skills_registry):
    return (
        skills_registry.get("executing-two-arm-plans-with-a-temporal-plan-graph")
        .canonical_scripts["run_tpg"]
        .module
    )


@pytest.fixture(scope="module")
def crossing(tpg):
    """A pair of reaches that collide if both arms go at once, made safe by holding arm b for 2 s."""
    sp = tpg._spheres_module()
    m = sp._model()
    ba, bb = sp._base(m, 0, None), sp._base(m, 1, None)
    rng = np.random.default_rng(1)
    lim = np.array([(-2.6, 3.0), (0, 3.6), (0, 3.6), (-1.57, 1.57), (-1.57, 1.57), (-2.0, 2.0)])
    while True:
        qa, qb = rng.uniform(lim[:, 0], lim[:, 1]), rng.uniform(lim[:, 0], lim[:, 1])
        if (
            sp.clearance(qa, qb, ba, bb, m) < -0.03
            and sp.clearance(qa, np.zeros(6), ba, bb, m) > 0.05
            and sp.clearance(np.zeros(6), qb, ba, bb, m) > 0.05
        ):
            break
    a = {"times": [0.0, 0.5, 1.0], "joints": [Z, list(qa), Z]}
    b = {"times": [0.0, 1.2, 1.7, 2.2], "joints": [Z, Z, list(qb), Z]}
    return a, b


class Robot:
    def __init__(self, delay=(0.0, 0.0), refuse=None):
        self.delay, self.refuse, self.log, self.lock = delay, refuse, [], threading.Lock()

    def move(self, joint_config, arm_id=0, **_):
        if self.refuse is not None and self.refuse(arm_id):
            raise ToolError("robot.move_to_joints", "joint limit")
        time.sleep(self.delay[arm_id])
        with self.lock:
            self.log.append(arm_id)
        return {"reached": True}


def test_apart_arms_have_no_edges(tpg):
    a = {"times": [0.0, 1.0], "joints": [Z, Z]}
    r = Robot()
    out = tpg.run(FakeContext({"robot.move_to_joints": r.move}), trajectory_a=a, trajectory_b=a)
    assert out["route"] == "both_done" and out["n_edges"] == 0 and out["waits"] == [0, 0]


def test_crossing_plans_get_edges_and_stay_apart_with_a_slow_arm(tpg, crossing):
    a, b = crossing
    r = Robot(
        delay=(0.02, 0.0)
    )  # arm a runs slower than planned; b would catch up without the edges
    out = tpg.run(FakeContext({"robot.move_to_joints": r.move}), trajectory_a=a, trajectory_b=b)
    assert out["n_edges"] >= 1
    assert out["route"] == "both_done", out["detail"]
    assert out["waits"][1] >= 1 and out["min_clearance_m"] >= tpg.MARGIN


def test_graph_only_and_start_collision(tpg, crossing):
    a, b = crossing
    out = tpg.run(FakeContext({}), trajectory_a=a, trajectory_b=b, execute=False)
    assert out["n_edges"] >= 1 and all(len(e) == 4 for e in out["edges"])
    qa = a["joints"][1]
    qb = b["joints"][2]
    out = tpg.run(
        FakeContext({}),
        trajectory_a={"times": [0, 1], "joints": [qa, Z]},
        trajectory_b={"times": [0, 1], "joints": [qb, Z]},
    )
    assert out["route"] == "start_collision"


def test_a_refused_move_stops_with_dependency_timeout(tpg):
    a = {"times": [0.0, 1.0], "joints": [Z, Z]}
    r = Robot(refuse=lambda arm: arm == 1)
    out = tpg.run(FakeContext({"robot.move_to_joints": r.move}), trajectory_a=a, trajectory_b=a)
    assert out["route"] == "dependency_timeout" and "refused" in out["detail"]


def test_bad_plan(tpg):
    with pytest.raises(ValueError, match="increasing"):
        tpg.run(
            FakeContext({}),
            trajectory_a={"times": [1.0, 0.0], "joints": [Z, Z]},
            trajectory_b={"times": [0, 1], "joints": [Z, Z]},
        )
