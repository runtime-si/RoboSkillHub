"""handing-over-with-synchronized-clamping with a fake two-arm robot."""

from __future__ import annotations

import pytest
from gap.testing import FakeContext
from gap_core.errors import ToolError

DOWN = {"w": 0.0, "x": 1.0, "y": 0.0, "z": 0.0}
POSE = {"position": {"x": 0.3, "y": 0.0, "z": 0.25}, "rotation": DOWN}


@pytest.fixture()
def ho(skills_registry):
    mod = (
        skills_registry.get("handing-over-with-synchronized-clamping")
        .canonical_scripts["clamp_handover"]
        .module
    )
    mod.CLEARANCE = lambda ctx, arm, other, poses, grip=1.0: (0.05, "fake")
    yield mod
    mod.CLEARANCE = mod.clearance


class Two:
    """Arm 0 holds the object; the receiver's grip catches it unless miss; slip drops it when the giver opens."""

    def __init__(self, miss=False, slip=False, refuse=False, giver_empty=False, ik=None):
        self.ik = ik or (lambda arm_id, p: True)
        self.width = {0: 0.0 if giver_empty else 0.4, 1: 1.0}
        self.miss, self.slip, self.refuse = miss, slip, refuse
        self.log = []

    def tools(self):
        return {
            "robot.get_gripper": lambda arm_id=0, **_: {"position": self.width[arm_id]},
            "robot.open_gripper": self.open,
            "robot.close_gripper": self.close,
            "robot.go_to_pose": self.go,
            "robot.get_ee_pose": lambda arm_id=0, **_: {
                "pose": {"position": {"x": 0.3, "y": 0.1, "z": 0.25}, "rotation": DOWN}
            },
            "robot.wait_steps": {},
            "robot.go_to_pose_cartesian": self.go,
            "robot.solve_ik": lambda pose, arm_id=0, **_: {
                "success": self.ik(arm_id, pose["position"])
            },
        }

    def open(self, arm_id=0, **_):
        self.log.append(("open", arm_id))
        if arm_id == 0 and self.slip:
            self.width[1] = 0.0
        self.width[arm_id] = 1.0
        return {}

    def close(self, arm_id=0, **_):
        self.log.append(("close", arm_id))
        self.width[arm_id] = 0.0 if self.miss and arm_id == 1 else 0.4
        return {}

    def go(self, pose, arm_id=0, **_):
        self.log.append(("go", arm_id))
        if self.refuse and arm_id == 1:
            raise ToolError("robot.go_to_pose", "unreachable")
        return {"reached": True}


def test_giver_opens_only_after_the_receiver_holds(ho):
    two = Two()
    out = ho.run(FakeContext(two.tools()), receiver_pose=POSE)
    assert out["route"] == "handed_over"
    assert two.log.index(("close", 1)) < two.log.index(("open", 0))


def test_receiver_miss_keeps_the_giver_holding(ho):
    two = Two(miss=True)
    out = ho.run(FakeContext(two.tools()), receiver_pose=POSE)
    assert out["route"] == "receiver_missed" and ("open", 0) not in two.log and two.width[0] == 0.4


def test_slip_after_release_is_dropped(ho):
    out = ho.run(FakeContext(Two(slip=True).tools()), receiver_pose=POSE)
    assert out["route"] == "dropped"


def test_nothing_in_the_giver_and_unreachable(ho):
    assert (
        ho.run(FakeContext(Two(giver_empty=True).tools()), receiver_pose=POSE)["route"] == "dropped"
    )
    out = ho.run(FakeContext(Two(refuse=True).tools()), receiver_pose=POSE)
    assert out["route"] == "unreachable" and "receiver pre-grasp" in out["detail"]


def test_bad_arms(ho):
    with pytest.raises(ValueError, match="differ"):
        ho.run(FakeContext({}), receiver_pose=POSE, giver_arm=1, receiver_arm=1)


def test_unreachable_point_moves_along_the_line(ho):
    # the receiver reaches nothing with y > 0.0 + 1 mm: the point moves towards it (-y here)
    two = Two(ik=lambda arm, p: arm == 0 or p["y"] <= -0.02)
    out = ho.run(FakeContext(two.tools()), receiver_pose=POSE)
    assert out["route"] == "handed_over" and out["handover_shift_m"] == pytest.approx(0.03)
    assert two.log[0] == ("go", 0)


def test_nowhere_reachable_moves_nothing(ho):
    two = Two(ik=lambda arm, p: arm == 0)
    out = ho.run(FakeContext(two.tools()), receiver_pose=POSE)
    assert out["route"] == "unreachable" and not [e for e in two.log if e[0] == "go"]
    assert ("open", 0) not in two.log


def test_measured_margin_backs_off_and_tries_another_approach(ho):
    reads = iter(
        [(0.05, "p")] * 3 + [(0.004, "link3-link2")] * 3 + [(0.05, "p")] * 3 + [(0.03, "m")] * 3
    )
    ho.CLEARANCE = lambda ctx, arm, other, poses, grip=1.0: next(reads)
    two = Two()
    out = ho.run(FakeContext(two.tools()), receiver_pose=POSE)
    assert out["route"] == "handed_over" and out["approach_yaw_deg"] == 25.0
    assert out["min_clearance_m"] == pytest.approx(0.03) and "4.0 mm" in out["detail"]


def test_no_approach_keeps_the_margin(ho):
    ho.CLEARANCE = lambda ctx, arm, other, poses, grip=1.0: (0.002, "link6-link6")
    two = Two()
    out = ho.run(FakeContext(two.tools()), receiver_pose=POSE)
    assert (
        out["route"] == "no_clearance"
        and ("open", 0) not in two.log
        and ("close", 1) not in two.log
    )


def test_closing_jaws_are_checked_down_to_the_giver_opening(ho):
    # open jaws clear the giver; at the giver's opening (0.4) the tips come within 2 mm at yaw 0
    seen, yawed = [], [False]

    def clearance(ctx, arm, other, poses, grip=1.0):
        seen.append(round(grip, 2))
        if poses:
            yawed[0] = poses[-1]["rotation"] != DOWN
        return (0.002 if grip < 0.5 and not yawed[0] else 0.03), "tip_left-tip_right"

    ho.CLEARANCE = clearance
    two = Two()
    out = ho.run(FakeContext(two.tools()), receiver_pose=POSE)
    assert out["route"] == "handed_over" and out["approach_yaw_deg"] == 25.0
    assert min(seen) == pytest.approx(0.4) and max(seen) == 1.0
    assert "predicted 2.0 mm" in out["detail"] and "jaws 0.40" in out["detail"]


def test_unreachable_names_the_arm(ho):
    out = ho.run(FakeContext(Two(ik=lambda arm, p: arm == 0).tools()), receiver_pose=POSE)
    assert out["route"] == "unreachable" and "receiver 9" in out["detail"]
