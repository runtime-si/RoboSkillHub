"""One YAM hand's world-frame targets and measured feedback at closure and lift."""

import runpy
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "skills/grasping-with-yam/scripts/yam_grasp.py"
grasp = runpy.run_path(str(SCRIPT))["run"]
POINT = {"x": 0.42, "y": 0.0, "z": 0.025}
ROTATION = {"w": 0.5, "x": 0.5, "y": -0.5, "z": 0.5}


class Arm:
    def __init__(self, *, stroke=0.08, reading=0.43, lifted=0.43, refuse=None):
        self.stroke = stroke
        self.reading = reading
        self.lifted = lifted
        self.refuse = refuse
        self.moves = []
        self.commands = []
        self.pose = {"position": {"x": 0.3, "y": 0.2, "z": 0.2}, "rotation": ROTATION}
        self.measured = True

    def tool(self, name, **kwargs):
        if name == "robot.grasp_frame":
            assert kwargs == {"close_heading_deg": -90, "tilt_deg": 0}
            return {"rotation": ROTATION, "stroke": self.stroke}
        if name == "robot.set_gripper":
            assert kwargs.keys() == {"position"}
            self.commands.append(kwargs["position"])
            return {"position": kwargs["position"]}
        if name == "robot.go_to_pose":
            assert kwargs.keys() == {"pose"}
            self.moves.append(kwargs["pose"])
            if self.refuse == len(self.moves):
                return {"completed": False}
            self.pose = kwargs["pose"]
            if len(self.moves) == 2:
                # The measured hand settled slightly to the side and above the target.
                self.pose = {**self.pose, "position": {**POINT, "x": 0.418, "z": 0.029}}
            return {"pose": self.pose}
        if name == "robot.wait_steps":
            assert kwargs == {"steps": 10}
            return {"completed": True}
        assert not kwargs
        if name == "robot.get_ee_pose":
            return {"pose": self.pose}
        assert name == "robot.get_gripper"
        value = self.lifted if len(self.moves) == 3 else max(self.reading, self.commands[-1])
        return {"position": value, "measured": self.measured}


@pytest.mark.parametrize("stroke", [0.08, 0.094])
def test_uses_hand_frame_and_lifts_from_measured_xy(stroke):
    arm = Arm(stroke=stroke)
    out = grasp(arm, POINT, -90, 0.14, 0.125)
    assert arm.commands == [1.0, 0.75, 0.5, 0.25]
    assert [m["position"] for m in arm.moves] == [
        {**POINT, "z": 0.14},
        POINT,
        {**POINT, "x": 0.418, "z": 0.125},
    ]
    assert all(m["rotation"] == ROTATION for m in arm.moves)
    assert out["pose"] == arm.pose
    assert out["route"] == "possible_hold"
    assert out["opening"] == out["closed_opening"] == 0.43
    assert out["opening_m"] == pytest.approx(0.43 * stroke)
    assert out["lift_m"] == pytest.approx(0.096)
    assert out["command"] == arm.commands[-1]
    assert out["contact_opening"] == pytest.approx(arm.commands[-1] + 0.002 / stroke)


def test_residual_is_metric_across_strokes():
    # A 2.3% residual means 1.84 mm on one hand and 2.16 mm on the other.
    short = grasp(Arm(stroke=0.080, reading=0.023, lifted=0.023), POINT, -90, 0.14, 0.125)
    long = grasp(Arm(stroke=0.094, reading=0.023, lifted=0.023), POINT, -90, 0.14, 0.125)
    assert short["route"] == "empty"
    assert long["route"] == "possible_hold"


@pytest.mark.parametrize(
    ("reading", "lifted", "route"),
    [
        (0, 0, "empty"),
        (0.43, 0.25, "slipped"),
        (0.43, 0.33, "slipped"),
        (1.0, 1.0, "unverified"),
        (0.43, float("nan"), "unverified"),
        (0.43, None, "unverified"),
    ],
)
def test_checks_measured_opening_after_lift(reading, lifted, route):
    arm = Arm(reading=reading, lifted=lifted)
    assert grasp(arm, POINT, -90, 0.14, 0.125)["route"] == route


def test_position_echo_without_measurement_is_unverified():
    arm = Arm()
    arm.measured = False
    out = grasp(arm, POINT, -90, 0.14, 0.125)
    assert out["route"] == "unverified"
    assert out["opening_m"] == out["opening"] == -1.0


@pytest.mark.parametrize("leg", [1, 2, 3])
def test_motion_rejection_reports_pose_and_last_command(leg):
    arm = Arm(refuse=leg)
    result = grasp(arm, POINT, -90, 0.14, 0.125)
    assert result["route"] == "rejected"
    assert result["pose"] == arm.pose
    assert len(arm.moves) == leg
    if leg < 3:
        assert arm.commands == [1.0]
    else:
        assert arm.commands[-1] == 0.25
