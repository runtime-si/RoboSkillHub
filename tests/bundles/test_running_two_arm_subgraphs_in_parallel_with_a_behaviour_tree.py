"""running-two-arm-subgraphs-in-parallel-with-a-behaviour-tree with fake skills on a fake two-arm robot."""

from __future__ import annotations

import json
import threading
import time

import pytest
from gap.testing import FakeContext


@pytest.fixture()
def bt(skills_registry):
    mod = (
        skills_registry.get("running-two-arm-subgraphs-in-parallel-with-a-behaviour-tree")
        .canonical_scripts["run_bt"]
        .module
    )
    mod.RUNNERS.clear()
    yield mod
    mod.RUNNERS.clear()


class Robot:
    def __init__(self):
        self.calls, self.lock = [], threading.Lock()

    def tools(self):
        def go(arm_id=0, **_):
            with self.lock:
                self.calls.append(("go", arm_id, time.monotonic()))
            time.sleep(0.05)
            return {"reached": True}

        def wait(steps=30, timeout_s=0.0):
            return {"waited": steps}

        return {
            "robot.go_to_pose": go,
            "robot.get_observation": lambda **kw: {"kw": kw},
            "robot.wait_steps": wait,
        }


def _skill(moves=1, route="done", delay=0.0, log=None):
    def run(ctx, tag=""):
        for _ in range(moves):
            ctx.tool("robot.go_to_pose", pose={})
            time.sleep(delay)
        if log is not None:
            log.append(tag)
        return {"route": route}

    return run


def _ctx(robot):
    return FakeContext(robot.tools())


def test_binds_each_branch_to_its_arm_and_all_succeed(bt):
    r = Robot()
    bt.RUNNERS["mv"] = (_skill(2), {"done"})
    out = bt.run(
        _ctx(r),
        [{"arm_id": 0, "steps": [{"skill": "mv"}]}, {"arm_id": 1, "steps": [{"skill": "mv"}]}],
    )
    assert out["route"] == "all_succeeded"
    assert sorted(a for _, a, _ in r.calls) == [0, 0, 1, 1]
    # the two arms overlapped in time
    t0 = [t for _, a, t in r.calls if a == 0]
    t1 = [t for _, a, t in r.calls if a == 1]
    assert min(t1) < max(t0) and min(t0) < max(t1)


def test_success_on_one_stops_the_slow_branch(bt):
    r = Robot()
    bt.RUNNERS["fast"] = (_skill(1), {"done"})
    bt.RUNNERS["slow"] = (_skill(20, delay=0.05), {"done"})
    out = bt.run(
        _ctx(r),
        [{"arm_id": 0, "steps": [{"skill": "fast"}]}, {"arm_id": 1, "steps": [{"skill": "slow"}]}],
        policy="one",
    )
    assert out["route"] == "one_succeeded" and out["first_done"] == 0
    assert json.loads(out["branch_routes"])[1] == "stopped"
    assert sum(1 for _, a, _ in r.calls if a == 1) < 20


def test_failing_branch_fails_the_parallel_and_stops_the_other(bt):
    r = Robot()
    bt.RUNNERS["bad"] = (_skill(1, route="missed"), {"done"})
    bt.RUNNERS["slow"] = (_skill(20, delay=0.05), {"done"})
    out = bt.run(
        _ctx(r),
        [{"arm_id": 0, "steps": [{"skill": "bad"}]}, {"arm_id": 1, "steps": [{"skill": "slow"}]}],
    )
    assert out["route"] == "branch_failed" and "missed" in out["detail"]
    assert sum(1 for _, a, _ in r.calls if a == 1) < 20


def test_sequence_stops_at_first_failure(bt):
    log = []
    bt.RUNNERS["a"] = (_skill(1, route="missed", log=log), {"done"})
    bt.RUNNERS["b"] = (_skill(1, log=log), {"done"})
    out = bt.run(
        _ctx(Robot()),
        [
            {
                "arm_id": 0,
                "steps": [
                    {"skill": "a", "inputs": {"tag": "a"}},
                    {"skill": "b", "inputs": {"tag": "b0"}},
                ],
            },
            {"arm_id": 1, "steps": [{"skill": "b", "inputs": {"tag": "b1"}}]},
        ],
    )
    assert out["route"] == "branch_failed" and "b0" not in log


def test_region_mutex_serialises_and_times_out(bt):
    spans = {}

    def hold(ctx, tag=""):
        t = time.monotonic()
        ctx.tool("robot.go_to_pose", pose={})
        time.sleep(0.2)
        spans[tag] = (t, time.monotonic())
        return {"route": "done"}

    bt.RUNNERS["hold"] = (hold, {"done"})
    branches = [
        {"arm_id": a, "steps": [{"skill": "hold", "region": "handover", "inputs": {"tag": str(a)}}]}
        for a in (0, 1)
    ]
    out = bt.run(_ctx(Robot()), branches)
    assert out["route"] == "all_succeeded" and out["region_waits"] == 1
    (s0, e0), (s1, e1) = spans["0"], spans["1"]
    assert e0 <= s1 or e1 <= s0
    out = bt.run(_ctx(Robot()), branches, region_timeout=0.05)
    assert out["route"] == "region_timeout"


def test_two_arm_reads_are_not_bound(bt):
    seen = []

    def look(ctx):
        seen.append(ctx.tool("robot.get_observation")["kw"])
        ctx.tool("robot.wait_steps", steps=5)
        return {"route": "done"}

    bt.RUNNERS["look"] = (look, None)
    out = bt.run(
        _ctx(Robot()),
        [{"arm_id": 0, "steps": [{"skill": "look"}]}, {"arm_id": 1, "steps": [{"skill": "look"}]}],
    )
    assert out["route"] == "all_succeeded" and seen == [{}, {}]


@pytest.mark.parametrize(
    "branches,policy",
    [
        ([{"arm_id": 0, "steps": [{"skill": "x"}]}], "all"),
        (
            [{"arm_id": 0, "steps": [{"skill": "x"}]}, {"arm_id": 0, "steps": [{"skill": "x"}]}],
            "all",
        ),
        ([{"arm_id": 0, "steps": [{"skill": "x"}]}, {"arm_id": 1, "steps": []}], "all"),
        (
            [{"arm_id": 0, "steps": [{"skill": "x"}]}, {"arm_id": 1, "steps": [{"skill": "x"}]}],
            "any",
        ),
        (
            [{"arm_id": 0, "steps": [{"skill": "nope"}]}, {"arm_id": 1, "steps": [{"skill": "x"}]}],
            "all",
        ),
    ],
)
def test_invalid_inputs_move_nothing(bt, branches, policy):
    r = Robot()
    bt.RUNNERS["x"] = (_skill(1), None)
    out = bt.run(_ctx(r), branches, policy=policy)
    assert out["route"] == "invalid" and not r.calls
