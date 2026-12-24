"""Placing with the object's place in the hand as it was measured after the lift."""

import runpy
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "skills/placing-with-yam/scripts/yam_place.py"
module = runpy.run_path(str(SCRIPT))
place, turned = module["run"], module["_turned"]
START = {"x": 0.30, "y": -0.09, "z": 0.10}
TARGET = {"x": 0.35, "y": 0.06, "z": 0.075}
DOWN = {"w": 0.5, "x": -0.5, "y": 0.5, "z": -0.5}
LEANT = {"w": 0.6124, "x": -0.3536, "y": 0.6124, "z": -0.3536}
HELD = {"x": 0.004, "y": 0.015, "z": 0.03}
HEIGHT = 0.16


class Arm:
    def __init__(self, reachable=True, frame=DOWN):
        self.pose = {"position": START, "rotation": DOWN}
        self.reachable, self.frame = reachable, frame
        self.moves, self.checked, self.opened = [], [], False

    def tool(self, name, **kwargs):
        if name == "robot.get_ee_pose":
            return {"pose": self.pose}
        if name == "robot.go_to_pose":
            self.pose = kwargs["pose"]
            self.moves.append(kwargs["pose"])
            return {"completed": True}
        if name == "robot.check_motion_path":
            self.checked.append(kwargs["poses"])
            return {"reachable": self.reachable}
        if name == "robot.grasp_frame":
            return {"rotation": self.frame}
        if name == "robot.get_gripper":
            return {"position": 0.98 if self.opened else 0.4, "measured": True}
        assert name == "robot.set_gripper" and kwargs == {"position": 1.0}
        self.opened = True
        return {"position": 1.0}


def over(point, rotation, held=HELD):
    """Where the tool centre has to be for the held object to be over ``point``."""
    x, y, _ = turned(rotation, [held[k] for k in "xyz"])
    return pytest.approx(point["x"] - x), pytest.approx(point["y"] - y)


def xy(pose):
    return pose["position"]["x"], pose["position"]["y"]


def test_without_a_measurement_nothing_changes():
    plain, empty = Arm(), Arm()
    assert place(plain, TARGET, HEIGHT)["route"] == "released"
    assert place(empty, TARGET, HEIGHT, held_offset={})["route"] == "released"
    assert plain.moves == empty.moves


def test_the_object_not_the_hand_goes_over_the_point():
    arm = Arm()
    result = place(arm, TARGET, HEIGHT, held_offset=HELD)
    assert result["route"] == "released"
    lift, carry, lower = arm.moves[:3]
    assert xy(lift) == (START["x"], START["y"])
    assert xy(carry) == over(TARGET, DOWN) and carry["position"]["z"] == HEIGHT
    assert xy(lower) == over(TARGET, DOWN) and lower["position"]["z"] == TARGET["z"]


def test_the_measurement_replaces_the_picks_offset():
    arm, other = Arm(), Arm()
    place(arm, TARGET, HEIGHT, held_offset=HELD, object_offset={"x": 0.05, "y": 0.05, "z": 0.0})
    place(other, TARGET, HEIGHT, held_offset=HELD)
    assert arm.moves == other.moves


def test_a_planned_vertical_release_is_moved_to_the_measured_object():
    arm = Arm()
    pose = {"position": {"x": 0.33, "y": 0.05, "z": 0.2}, "rotation": LEANT}
    result = place(arm, TARGET, HEIGHT, carry_pose=pose, release_pose=pose, held_offset=HELD)
    assert result["route"] == "released"
    carry, lower = arm.moves[:2]
    assert xy(carry) == over(TARGET, LEANT) and carry["position"]["z"] == 0.2
    assert xy(lower) == over(TARGET, LEANT) and lower["position"]["z"] == TARGET["z"]
    assert carry["rotation"] == lower["rotation"] == LEANT
    assert arm.checked[0] == [carry, lower]


def test_a_planned_release_at_another_attitude_moves_both_poses():
    arm = Arm()
    carry_pose = {"position": {"x": 0.33, "y": 0.05, "z": 0.2}, "rotation": DOWN}
    release_pose = {"position": {"x": 0.34, "y": 0.055, "z": 0.09}, "rotation": LEANT}
    place(arm, TARGET, HEIGHT, carry_pose=carry_pose, release_pose=release_pose, held_offset=HELD)
    carry, lower = arm.moves[:2]
    assert xy(carry) == over(TARGET, DOWN) and carry["position"]["z"] == 0.2
    assert xy(lower) == over(TARGET, LEANT) and lower["position"]["z"] == 0.09
    assert carry["rotation"] == DOWN and lower["rotation"] == LEANT


def test_planned_poses_stand_when_the_moved_ones_are_out_of_reach():
    arm = Arm(reachable=False)
    carry_pose = {"position": {"x": 0.33, "y": 0.05, "z": 0.2}, "rotation": DOWN}
    release_pose = {"position": {"x": 0.34, "y": 0.055, "z": 0.09}, "rotation": LEANT}
    place(arm, TARGET, HEIGHT, carry_pose=carry_pose, release_pose=release_pose, held_offset=HELD)
    carry, lower = arm.moves[:2]
    assert carry == carry_pose
    assert lower == release_pose


def test_a_release_planned_here_uses_the_attitude_it_lets_go_at():
    arm = Arm(frame=LEANT)
    place(arm, TARGET, HEIGHT, close_heading_deg=30.0, held_offset=HELD)
    lowest = min(arm.moves, key=lambda pose: pose["position"]["z"])
    assert lowest["rotation"] == LEANT
    assert xy(lowest) == over(TARGET, LEANT)
