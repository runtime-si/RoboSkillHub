"""handing-over-with-synchronized-clamping with a fake two-arm robot."""

from __future__ import annotations

import pytest
from gap.testing import FakeContext
from gap_core.errors import ToolError

DOWN = {"w": 0.0, "x": 1.0, "y": 0.0, "z": 0.0}
POSE = {"position": {"x": 0.3, "y": 0.0, "z": 0.25}, "rotation": DOWN}


@pytest.fixture(scope="module")
def ho(skills_registry):
    return (
        skills_registry.get("handing-over-with-synchronized-clamping")
        .canonical_scripts["clamp_handover"]
        .module
    )


class Two:
    """Arm 0 holds the object; the receiver's grip catches it unless miss; slip drops it when the giver opens."""

    def __init__(self, miss=False, slip=False, refuse=False, giver_empty=False):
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
