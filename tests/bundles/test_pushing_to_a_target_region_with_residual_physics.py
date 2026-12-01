"""pushing-to-a-target-region-with-residual-physics: push model, residual fit and the closed loop against a fake table."""

from __future__ import annotations

import math

import numpy as np
import pytest
from gap.testing import FakeContext

BUNDLE = "pushing-to-a-target-region-with-residual-physics"
ROT = {"w": 0.0, "x": 1.0, "y": 0.0, "z": 0.0}
HALF = [0.024, 0.012, 0.004]


@pytest.fixture(scope="module")
def push(skills_registry):
    b = skills_registry.get(BUNDLE)
    assert b.kind == "skill"
    return b.canonical_scripts["push_to_region"].module


class Table:
    """The object slides `slip` x the hand's travel past contact (a pusher sweeping low over it)."""

    def __init__(self, obj=(0.40, 0.0), slip=0.7, refuse=False, lose_after=None):
        self.hand = [0.3, 0.0, 0.2]
        self.obj = np.array(obj, float)
        self.slip = slip
        self.refuse = refuse
        self.lose_after = lose_after
        self.pushes = 0

    def _move(self, pose, **_):
        if self.refuse:
            return {"outcome": "unreachable", "reason": "ik"}
        new = [float(pose["position"][k]) for k in "xyz"]
        if new[2] < 0.05 and self.hand[2] < 0.05:
            travel = np.array(new[:2]) - np.array(self.hand[:2])
            self.obj = self.obj + self.slip * travel
            self.pushes += 1
        self.hand = new
        return {"outcome": "reached"}

    def tools(self):
        def locate(**_):
            if self.lose_after is not None and self.pushes >= self.lose_after:
                return {"obb": None}
            return {"obb": {"center": [*self.obj, 0.004], "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}}}

        return {
            "robot.get_ee_pose": lambda **_: {"pose": {"position": dict(zip("xyz", self.hand, strict=True)), "rotation": ROT}},
            "robot.go_to_pose": self._move,
            "robot.go_to_pose_cartesian": self._move,
            "robot.close_gripper": lambda **_: None,
            "robot.grasp_frame": lambda **_: {"rotation": ROT},
            "cam.locate": locate,
        }


ARGS = dict(region_half_extents=[0.015, 0.015], object_half_extents=HALF, locate_tool="cam.locate")


def test_centred_push_moves_the_object_straight_by_the_travel(push):
    assert push.physics(0, 0.0, 0.06, (0.024, 0.012)) == pytest.approx([-0.06, 0.0, 0.0], abs=1e-6)


def test_off_centre_push_turns_the_object(push):
    d = push.physics(0, 0.6, 0.06, (0.024, 0.012))
    assert d[2] > 0.1 and abs(d[0]) < 0.06
    assert push.physics(0, -0.6, 0.06, (0.024, 0.012))[2] == pytest.approx(-d[2])


def test_quarter_turn_side_pushes_along_object_y(push):
    d = push.physics(1, 0.0, 0.05, (0.024, 0.012))
    assert d[:2] == pytest.approx([0.0, -0.05], abs=1e-6)


def test_residual_fits_a_constant_shortfall(push):
    r = push.Residual([{"side": 0, "offset": 0.0, "distance": 0.06, "residual": [0.018, 0.0, 0.0]}] * 4, ridge=1e-6)
    assert r(0, 0.0, 0.06)[0] == pytest.approx(0.018, abs=1e-3)


def test_already_in_region_makes_no_push(push):
    t = Table()
    out = push.run(FakeContext(t.tools()), region_center=[0.405, 0.0], **ARGS)
    assert out["route"] == "in_region" and out["pushes"] == 0 and t.pushes == 0


def test_closed_loop_reaches_the_region_despite_slip(push):
    t = Table(slip=0.7)
    out = push.run(FakeContext(t.tools()), region_center=[0.40, 0.12], **ARGS)
    assert out["route"] == "in_region", out
    assert np.linalg.norm(t.obj - [0.40, 0.12]) <= 0.015 * math.sqrt(2)
    assert len(out["history"]) == out["pushes"] >= 1


def test_residual_learns_the_slip_and_the_history_carries_over(push):
    t = Table(slip=0.5)
    out = push.run(FakeContext(t.tools()), region_center=[0.40, 0.15], max_pushes=8, **ARGS)
    assert out["route"] == "in_region", out
    # a shortfall: observed travel smaller than physics predicts, so the residual points back along +x of the push frame
    assert np.mean([h["residual"][0] for h in out["history"]]) > 0.0
    t2 = Table(slip=0.5)
    again = push.run(FakeContext(t2.tools()), region_center=[0.40, 0.15], max_pushes=8, history=out["history"], **ARGS)
    assert again["route"] == "in_region" and again["pushes"] <= out["pushes"]


def test_lost_object_routes(push):
    out = push.run(FakeContext(Table(lose_after=1).tools()), region_center=[0.40, 0.12], **ARGS)
    assert out["route"] == "lost_object" and out["pushes"] == 1


def test_refused_hover_routes_unreachable(push):
    out = push.run(FakeContext(Table(refuse=True).tools()), region_center=[0.40, 0.12], **ARGS)
    assert out["route"] == "unreachable" and "hover" in out["detail"]


def test_max_pushes_when_the_object_barely_moves(push):
    out = push.run(FakeContext(Table(slip=0.02).tools()), region_center=[0.40, 0.12], max_pushes=2, **ARGS)
    assert out["route"] == "max_pushes" and out["pushes"] == 2
