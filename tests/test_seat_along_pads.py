"""Check the seat of an upright object along a leaning finger's pads."""

import json
import math
import runpy

import pytest
from conftest import REPO

from roboskillhub.catalog import load_catalog

script = runpy.run_path(
    str(REPO / "skills/seating-an-upright-object-along-the-pads/scripts/seat_along_pads.py")
)
seat, tolerated, seated = script["run"], script["tolerated"], script["seated"]
MARKER = {"x": 0.1505, "y": 0.1528, "z": 0.097}
TOP = 0.120
SHOULDER = {"x": -0.243, "y": -0.315, "z": 0.1}


class Arm:
    """An arm that leans its hand as the captured twin does and reaches where ``reach`` says."""

    def __init__(self, reach=lambda position: True, approach=True):
        self.reach, self.approach, self.asked = reach, approach, []

    def tool(self, name, **given):
        if name == "robot.grasp_frame":
            yaw, tilt = (math.radians(given[k]) for k in ("close_heading_deg", "tilt_deg"))
            frame = {"rotation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}, "shoulder": SHOULDER}
            if self.approach:
                frame["approach"] = {
                    "x": -math.sin(yaw) * math.sin(tilt),
                    "y": math.cos(yaw) * math.sin(tilt),
                    "z": -math.cos(tilt),
                }
            return frame
        assert name == "robot.check_motion_path"
        self.asked.append([pose["position"] for pose in given["poses"]])
        return {"reachable": all(self.reach(pose["position"]) for pose in given["poses"])}


def mm(value):
    return round(1000 * value)


def test_bundle_is_in_the_catalog():
    bundle = load_catalog(REPO).bundles["seating-an-upright-object-along-the-pads"]
    assert bundle.kind == "skill"


@pytest.mark.parametrize(
    ("lean_deg", "higher", "wrist", "tips"),
    [
        # The scans of 2026-12-22 in the captured twin, in 5 mm steps: held from, to.
        (34.0, 0.000, 0, 30),
        (34.0, 0.010, 0, 15),
        (10.6, 0.000, 5, 15),
    ],
)
def test_the_rule_is_within_one_step_of_the_scans(lean_deg, higher, wrist, tips):
    found = tolerated(0.0, MARKER["z"] + higher, math.radians(lean_deg), 0.0, TOP)
    assert abs(mm(found[0]) - wrist) <= 5
    assert abs(mm(found[1]) - tips) <= 5


def test_no_hold_is_left_with_the_hand_20_mm_high():
    assert tolerated(0.0, MARKER["z"] + 0.020, math.radians(34.0), 0.0, TOP) == (0.0, 0.0)


def test_a_leaning_hand_is_seated_further_out_and_lower():
    arm = Arm()
    out = seat(arm, MARKER, -30.0, TOP, tilt_deg=34.0)
    assert out["route"] == "seated"
    moved = [mm(out["grasp_point"][k] - MARKER[k]) for k in "xyz"]
    # 39 mm along a finger that leans 34 degrees toward (0.5, 0.866).
    assert moved == [11, 19, -33]
    assert mm(out["toward_wrist_m"]) == 25
    assert mm(out["toward_wrist_m"]) > mm(json.loads(out["given_json"])["toward_wrist_m"]) + 20
    assert out["contact_m"] > 0.045


def test_the_path_is_also_asked_for_further_from_the_shoulder():
    arm = Arm()
    out = seat(arm, MARKER, -30.0, TOP, tilt_deg=34.0)
    at, further = arm.asked[0]
    assert at == pytest.approx(out["grasp_point"])
    reach = [math.hypot(p["x"] - SHOULDER["x"], p["y"] - SHOULDER["y"]) for p in (at, further)]
    assert mm(reach[1] - reach[0]) == 8


def test_the_hand_offset_is_taken_off_what_is_asked():
    arm = Arm()
    out = seat(arm, MARKER, -30.0, TOP, tilt_deg=34.0, hand_offset={"x": -0.004, "y": -0.007, "z": 0.0})
    assert arm.asked[0][0]["x"] == pytest.approx(out["grasp_point"]["x"] + 0.004)
    assert arm.asked[0][0]["y"] == pytest.approx(out["grasp_point"]["y"] + 0.007)


def test_a_shallower_seat_is_taken_when_the_arm_does_not_reach_the_full_one():
    limit = math.hypot(MARKER["x"] - SHOULDER["x"], MARKER["y"] - SHOULDER["y"]) + 0.025

    def reach(position):
        return math.hypot(position["x"] - SHOULDER["x"], position["y"] - SHOULDER["y"]) < limit

    out = seat(Arm(reach), MARKER, -30.0, TOP, tilt_deg=34.0)
    assert out["route"] == "seated"
    assert mm(out["seat_m"]) == 26


def test_without_a_path_the_point_comes_back_as_given():
    out = seat(Arm(lambda position: False), MARKER, -30.0, TOP, tilt_deg=34.0)
    assert out["route"] == "as_given"
    assert out["grasp_point"] == MARKER
    assert out["seat_m"] == 0.0


def test_an_upright_hand_goes_deeper_without_moving_aside():
    out = seat(Arm(), MARKER, -30.0, TOP)
    assert out["route"] == "seated"
    assert [mm(out["grasp_point"][k] - MARKER[k]) for k in "xy"] == [0, 0]
    assert out["grasp_point"]["z"] < MARKER["z"] - 0.03


def test_an_object_wider_than_a_pad_is_left_alone():
    arm = Arm()
    out = seat(arm, MARKER, -30.0, TOP, tilt_deg=34.0, width_m=0.07)
    assert out["route"] == "as_given"
    assert not arm.asked


def test_a_low_object_gains_nothing():
    low = {"x": 0.1, "y": 0.1, "z": 0.012}
    out = seat(Arm(), low, 0.0, 0.035)
    assert out["route"] == "as_given"
    assert out["grasp_point"] == low


def test_the_tool_stays_over_the_support():
    out = seat(Arm(), {"x": 0.1, "y": 0.1, "z": 0.06}, 0.0, 0.075, support_z=0.03)
    assert out["grasp_point"]["z"] >= 0.03 + 0.004 - 1e-9


def test_the_lean_is_worked_out_when_the_frame_does_not_say_it():
    said = seat(Arm(), MARKER, -30.0, TOP, tilt_deg=34.0)["grasp_point"]
    worked = seat(Arm(approach=False), MARKER, -30.0, TOP, tilt_deg=34.0)["grasp_point"]
    assert worked == pytest.approx(said)
