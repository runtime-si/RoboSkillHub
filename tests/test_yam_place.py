"""Exercise the station's call signatures, release readback and world TCP waypoints offline."""

import runpy
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "skills/placing-with-yam/scripts/yam_place.py"
place = runpy.run_path(str(SCRIPT))["run"]
START = {"x": 0.30, "y": -0.09, "z": 0.10}
TARGET = {"x": 0.35, "y": 0.06, "z": 0.075}
ROTATION = {"w": 0.5, "x": -0.5, "y": 0.5, "z": -0.5}
HEIGHT = 0.16


class Arm:
    def __init__(self, before=0.4, after=0.98, reject=""):
        self.pose = {"position": START, "rotation": ROTATION}
        self.before = {"position": before, "measured": True}
        self.after = {"position": after, "measured": True}
        self.reject = reject
        self.moves = []
        self.opened = False

    def tool(self, name, **kwargs):
        if name == "robot.get_ee_pose":
            assert kwargs == {}
            return {"pose": self.pose}
        if name == "robot.go_to_pose":
            assert kwargs.keys() == {"pose"}
            leg = ("lift", "carry", "lower", "withdraw")[len(self.moves)]
            self.moves.append(kwargs["pose"])
            if self.reject == leg:
                return {"completed": False, "reason": "offline refusal"}
            self.pose = kwargs["pose"]
            if leg == "lower":
                # The measured TCP landed slightly off target.
                self.pose = {**self.pose, "position": {**self.pose["position"], "x": 0.347}}
            return {"completed": True}
        if name == "robot.get_gripper":
            assert kwargs == {}
            return self.after if self.opened else self.before
        assert name == "robot.set_gripper"
        assert kwargs == {"position": 1.0}
        if self.reject == "open":
            return {"ok": False, "reason": "offline refusal"}
        self.opened = True
        return {"position": 1.0}


def test_preserves_rotation_and_withdraws_from_measured_release_xy():
    arm = Arm()
    result = place(arm, TARGET, HEIGHT)
    assert result["route"] == "released"
    assert result["opening_before"] == 0.4
    assert result["opening_after"] == 0.98
    assert [p["position"] for p in arm.moves] == [
        {**START, "z": HEIGHT},
        {**TARGET, "z": HEIGHT},
        TARGET,
        {**TARGET, "x": 0.347, "z": HEIGHT},
    ]
    assert all(p["rotation"] == ROTATION for p in arm.moves)
    assert result["release_pose"]["position"] == {**TARGET, "x": 0.347}
    assert result["pose"] == arm.moves[-1]


@pytest.mark.parametrize(
    ("before", "after", "route"),
    [
        (0.4, 0.4, "not_released"),
        (0.4, 0.3, "not_released"),
        (0.0, 1.0, "unverified"),
        (1.0, 1.0, "unverified"),
        (0.4, float("nan"), "unverified"),
        (None, 1.0, "unverified"),
    ],
)
def test_only_readings_can_support_release(before, after, route):
    arm = Arm(before, after)
    result = place(arm, TARGET, HEIGHT)
    assert result["route"] == route
    assert arm.opened and result["pose"]["position"]["z"] == HEIGHT


@pytest.mark.parametrize("reading", [None, {}, {"measured": False, "position": 1.0}])
def test_measurement_unavailable_or_command_echo(reading):
    arm = Arm()
    arm.after = reading
    result = place(arm, TARGET, HEIGHT)
    assert result["route"] == "unverified"
    assert result["opening_after"] == -1.0


@pytest.mark.parametrize("leg", ["lift", "carry", "lower", "open", "withdraw"])
def test_command_failure_preserves_what_already_happened(leg):
    arm = Arm(reject=leg)
    result = place(arm, TARGET, HEIGHT)
    assert result["route"] == "rejected"
    assert "offline refusal" in result["note"]
    assert arm.opened == (leg == "withdraw")
    assert result["pose"] == arm.pose
    if leg == "withdraw":
        assert result["opening_after"] == 0.98


@pytest.mark.parametrize(
    ("before", "route"), [(0.75, "slipped"), (0.78, "slipped"), (0.83, "released")]
)
def test_missing_residual_before_open_is_distinct_from_release(before, route):
    arm = Arm(before=before)
    result = place(arm, TARGET, HEIGHT, contact_opening=0.78)
    assert result["route"] == route
    assert arm.opened and result["pose"]["position"]["z"] == HEIGHT
