"""The look at a held object, on frames drawn here: an ellipsoid over a table, seen from above."""

import json
import math
import runpy
from pathlib import Path

import numpy as np
import pytest

SCRIPT = (
    Path(__file__).parents[1]
    / "skills/measuring-a-held-object-from-fixed-cameras/scripts/measure_held.py"
)
module = runpy.run_path(str(SCRIPT))
measure, coloured = module["run"], module["coloured_points"]

LOOKS = json.dumps({"name": "mango", "colors": [{"h": [40, 60], "s": [0.6, 1.0], "v": [0.5, 1.0]}]})
YELLOW = json.loads(LOOKS)["colors"]
RADII = np.array([0.055, 0.034, 0.030])
EYE = np.array([0.15, 0.0, 0.7])
SIZE, FOCAL = (480, 360), 450.0
DOWN = {"w": 0.0, "x": 1.0, "y": 0.0, "z": 0.0}  # the camera looks straight down
PICKED_AT = np.array([0.10, 0.05, 0.030])  # the object's centre on the table
YAW = 0.3
HAND = np.array([0.20, -0.05, 0.20])  # the real hand at the look
TURN = math.radians(40)  # how far the wrist has turned about the vertical since the pick
STROKE = 0.09


def about_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def quaternion(angle):
    return {"w": math.cos(angle / 2), "x": 0.0, "y": 0.0, "z": math.sin(angle / 2)}


def frame(centre, yaw, hidden=None):
    """One RGB-D frame of the ellipsoid. ``hidden(points)`` says which of the seen points the hand covers."""
    width, height = SIZE
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    rays = np.stack([(u - width / 2) / FOCAL, -(v - height / 2) / FOCAL, -np.ones(u.shape)], -1)
    turn = about_z(-yaw)
    start, way = (turn @ (EYE - centre)) / RADII, (rays @ turn.T) / RADII
    a, b = (way**2).sum(-1), (way * start).sum(-1)
    inside = b**2 - a * (start @ start - 1)
    hit = inside > 0
    depth = np.where(hit, (-b - np.sqrt(np.where(hit, inside, 0))) / a, EYE[2])
    rgb = np.where(hit[..., None], [235, 190, 25], [128, 128, 128]).astype(np.uint8)
    if hidden is not None:
        covered = hit & hidden(EYE + rays * depth[..., None])
        rgb[covered] = (40, 40, 40)
    return {
        "name": "top",
        "rgb": rgb,
        "depth": depth.astype(np.float32),
        "intrinsics": [[FOCAL, 0, width / 2], [0, FOCAL, height / 2], [0, 0, 1]],
        "pose": {"position": dict(zip("xyz", EYE.tolist(), strict=True)), "rotation": DOWN},
    }


class Hand:
    """The four tools the look uses, answered from a scene."""

    def __init__(self, observation, known=(0.0, 0.0, 0.0)):
        self.observation, self.known = observation, np.array(known)
        self.heading = math.degrees(YAW) + 90  # the jaws closed across the object's short axis

    def tool(self, name, **kwargs):
        if name == "robot.grasp_frame":
            assert kwargs == {"close_heading_deg": self.heading, "tilt_deg": 0.0}
            return {"rotation": quaternion(YAW), "stroke": STROKE}
        if name == "robot.get_ee_pose":
            reported = HAND - self.known
            return {"pose": {"position": dict(zip("xyz", reported.tolist(), strict=True)), "rotation": quaternion(YAW + TURN)}}
        if name == "robot.get_gripper":
            return {"position": 2 * RADII[1] / STROKE, "measured": True}
        assert name == "robot.get_observation" and kwargs == {}
        return {"cameras": [self.observation]}


def scene(slip=0.0, droop=0.0, across=0.0, hide="fingers"):
    """The inputs of a look, the frame it sees and where the object's centre truly is."""
    before = coloured({"cameras": [frame(PICKED_AT, YAW)]}, YELLOW)
    close = about_z(YAW) @ [0.0, 1.0, 0.0]
    pads = np.cross([0.0, 0.0, -1.0], close)
    closed_at = PICKED_AT + [0.0, 0.0, -0.018]
    in_hand = PICKED_AT - closed_at + slip * pads + across * close + [0.0, 0.0, droop]
    centre = HAND + about_z(TURN) @ in_hand
    pads_now = about_z(TURN) @ pads

    def hidden(points):
        along = (points - HAND) @ pads_now
        covered = np.abs(along) < 0.021
        return covered | (along > 0) if hide == "one end" else covered

    given = {
        "appearance_json": LOOKS,
        "points_json": json.dumps(before.round(4).tolist()),
        "hand_point": dict(zip("xyz", closed_at.tolist(), strict=True)),
        "close_heading_deg": math.degrees(YAW) + 90,
        "object_offset": dict(zip("xyz", (PICKED_AT - closed_at).tolist(), strict=True)),
        "support_z": 0.0,
    }
    return given, frame(centre, YAW + TURN, hidden), centre


def off(result, centre):
    found = result["centre"]
    return math.hypot(found["x"] - centre[0], found["y"] - centre[1])


@pytest.mark.parametrize("slip", [0.012, -0.02, 0.016])
def test_finds_how_far_the_object_slid_along_the_pads(slip):
    given, seen, centre = scene(slip)
    result = measure(Hand(seen), **given)
    assert result["route"] == "measured" and result["source"] == "camera" and result["sides"] == "both"
    assert result["along_pads_m"] == pytest.approx(slip, abs=0.003)
    assert off(result, centre) < 0.003
    carried = result["carried_centre"]
    assert math.hypot(carried["x"] - centre[0], carried["y"] - centre[1]) == pytest.approx(abs(slip), abs=0.001)


def test_the_offset_is_in_the_hands_own_frame_and_means_the_real_hand():
    given, seen, centre = scene(0.012)
    known = (0.004, -0.007, 0.0)
    result = measure(Hand(seen, known), **given, hand_offset=dict(zip("xyz", known, strict=True)))
    assert off(result, centre) < 0.003
    held = result["held_offset"]
    back = about_z(YAW + TURN) @ [held["x"], held["y"], held["z"]]
    assert np.allclose(back[:2], (centre - HAND)[:2], atol=0.003)
    world = result["object_offset"]
    assert np.allclose([world["x"], world["y"]], (centre - HAND)[:2], atol=0.003)


@pytest.mark.parametrize("slip", [0.0, 0.004, -0.005])
def test_a_shift_the_look_cannot_tell_from_none_leaves_the_picks_estimate(slip):
    given, seen, centre = scene(slip)
    result = measure(Hand(seen), **given)
    assert result["route"] == "within_error" and result["source"] == "grasp"
    assert result["held_offset"] == {} and result["object_offset"] == pytest.approx(given["object_offset"])
    # What the look said is still on record.
    assert result["along_pads_m"] == pytest.approx(slip, abs=0.003)
    assert off(result, centre) < 0.003 and set(result["seen_offset"]) == set("xyz")
    assert "less than the 10 mm along the pads" in result["reason"]


def test_how_small_a_shift_counts_is_an_input():
    given, seen, centre = scene(0.005)
    result = measure(Hand(seen), **given, least_shift_m=0.002)
    assert result["route"] == "measured" and off(result, centre) < 0.003
    assert result["held_offset"] == result["seen_offset"]


def test_one_end_is_enough_and_says_so():
    given, seen, centre = scene(0.012, hide="one end")
    result = measure(Hand(seen), **given)
    assert result["route"] == "partial" and result["source"] == "camera, one end"
    assert result["sides"] == "minus"
    assert off(result, centre) < 0.004


def test_a_drooping_object_is_measured_lower():
    given, seen, _ = scene(0.0, droop=-0.008)
    result = measure(Hand(seen), **given)
    assert result["height_m"] == pytest.approx(-0.008, abs=0.003)


def test_the_middle_of_a_bent_object_stays_beside_the_stretch_the_jaws_hold():
    # The hand was sent to close 15 mm from the middle along the closing axis.
    given, seen, centre = scene(0.014, across=0.015)
    close = about_z(YAW) @ [0.0, 1.0, 0.0]
    aimed = PICKED_AT - 0.015 * close
    result = measure(Hand(seen), **given, grasp_point=dict(zip("xyz", aimed.tolist(), strict=True)))
    assert result["route"] == "measured"
    assert off(result, centre) < 0.003


def test_without_the_object_in_view_the_picks_estimate_stands():
    given, _, _ = scene()
    empty = frame(np.array([5.0, 5.0, 0.03]), 0.0)
    result = measure(Hand(empty), **given)
    assert result["route"] == "unseen" and result["source"] == "grasp"
    assert result["held_offset"] == {} and result["centre"] == {}
    assert result["object_offset"] == pytest.approx(given["object_offset"])
    assert result["carried_centre"]["z"] == pytest.approx(HAND[2] + 0.018, abs=1e-6)
    assert "0 points" in result["reason"]


def test_something_far_from_where_the_object_was_held_is_not_taken_for_it():
    given, seen, _ = scene(0.07)
    result = measure(Hand(seen), **given)
    assert result["route"] == "unseen" and result["held_offset"] == {}


def test_too_few_points_before_the_pick():
    given, seen, _ = scene()
    result = measure(Hand(seen), **{**given, "points_json": "[[0.1, 0.05, 0.06]]"})
    assert result["route"] == "unseen" and "too few" in result["reason"]
