"""Rim pinches of the YAM grasp ranker on synthetic bowls, cups and plates seen from above."""

import json
import math
import runpy
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).parents[1] / "skills/ranking-yam-grasps-from-points/scripts/yam_rank.py"
yam = runpy.run_path(str(SCRIPT))
STROKE = 0.094
BASE = {"x": 0.0, "y": 0.0, "z": 0.1}
CENTRE = (0.4, 0.0)


class Arm:
    """Answers with the pose the arm would take. ``refuse`` names the leg that has no path."""

    def __init__(self, refuse=lambda poses: None):
        self.refuse = refuse

    def tool(self, name, **args):
        if name == "robot.grasp_frame":
            a, t = (math.radians(args[k]) / 2 for k in ("close_heading_deg", "tilt_deg"))
            down = np.array([0.0, math.cos(a), math.sin(a), 0.0])
            axis = np.array([math.cos(2 * a), math.sin(2 * a), 0.0])
            q = yam["_times"](np.array([math.cos(t), *(math.sin(t) * axis)]), down)
            return {
                "rotation": dict(zip("wxyz", map(float, q), strict=True)),
                "stroke": STROKE,
                "shoulder": BASE,
            }
        assert name == "robot.check_motion_path"
        leg = self.refuse(args["poses"])
        if leg is None:
            return {"reachable": True}
        return {"reachable": False, "failed_index": leg, "reason": f"leg {leg}"}


def vessel(radius=0.06, wall=0.005, height=0.045, floor=0.008, slope=0.3, seed=0):
    """An open round container as cameras above it see it: rim, both faces of the wall, floor."""
    rng = np.random.default_rng(seed)

    def ring(r, z, count):
        a = rng.uniform(0, 2 * math.pi, count)
        return np.column_stack([CENTRE[0] + r * np.cos(a), CENTRE[1] + r * np.sin(a), z + 0 * a])

    inside = rng.uniform(floor, height, 900)
    return np.vstack(
        [
            ring(rng.uniform(radius - wall, radius, 900), height, 900),
            ring(radius, rng.uniform(height - 0.03, height, 600), 600),
            ring(radius - wall - slope * (height - inside), inside, 900),
            ring((radius - wall - slope * (height - floor)) * np.sqrt(rng.uniform(0, 1, 900)), floor, 900),
        ]
    )


def ranked(points, arm=None, height=0.045, half=0.06, **more):
    box = {
        "center": {"x": CENTRE[0], "y": CENTRE[1], "z": height / 2},
        "extent": {"x": half, "y": half, "z": height / 2},
    }
    return yam["run"](
        arm or Arm(), json.dumps(points.tolist()), box, hover_z=0.15, lift_z=0.15, support_z=0.0, **more
    )


def radial(found):
    """How far the pinch is from the middle, and how far its closing axis is off the way there."""
    at = found["grasp_point"]
    dx, dy = at["x"] - CENTRE[0], at["y"] - CENTRE[1]
    off = yam["_turn"](found["close_heading_deg"] - math.degrees(math.atan2(dy, dx)), 180.0)
    return math.hypot(dx, dy), abs(off)


def test_a_bowl_wider_than_the_hand_has_no_pinch_through_its_middle():
    found = ranked(vessel())
    assert found["route"] == "none_reachable"
    assert "does not fit" in found["reason"]


def test_a_bowl_is_taken_by_its_wall():
    found = ranked(vessel(), rim_pinches=True)
    assert found["route"] == "selected"
    far, off = radial(found)
    assert 0.050 < far < 0.060 and off < 6
    assert abs(found["grasp_point"]["z"] - (0.045 - 0.012)) < 1e-6
    assert found["width_m"] < yam["RIM_WALL_M"]
    listed = json.loads(found["candidates_json"])
    assert listed and all(row["kind"] == "rim" for row in listed)
    assert set(listed[0]["factors"]) == {"fit", "catch", "pads", "hangs"}


def test_both_crossings_of_the_rim_are_offered():
    grasps, _ = yam["walls"](
        {**yam["describe"](vessel(), {"center": {"x": 0.4, "y": 0.0, "z": 0.02}, "extent": {}}, 0.0)},
        STROKE,
        np.zeros((0, 3)),
    )
    assert len(grasps) == 36
    sides = {round(math.degrees(math.atan2(g["grasp_point"]["y"], g["grasp_point"]["x"] - 0.4)) / 10) for g in grasps}
    assert len(sides) == 36


def test_the_arm_decides_which_side_of_the_rim():
    near = ranked(vessel(), Arm(lambda poses: 1 if poses[1]["position"]["x"] > 0.4 else None), rim_pinches=True)
    far = ranked(vessel(), Arm(lambda poses: 1 if poses[1]["position"]["x"] < 0.4 else None), rim_pinches=True)
    assert near["route"] == far["route"] == "selected"
    assert near["grasp_point"]["x"] < 0.4 < far["grasp_point"]["x"]


def test_a_neighbour_outside_the_wall_leaves_that_side_out():
    rng = np.random.default_rng(1)
    # A block against the bowl on the side away from the arm.
    block = np.column_stack(
        [rng.uniform(0.465, 0.52, 400), rng.uniform(-0.05, 0.05, 400), rng.uniform(0.0, 0.06, 400)]
    )
    obj = yam["describe"](vessel(), {"center": {"x": 0.4, "y": 0.0, "z": 0.02}, "extent": {}}, 0.0)
    grasps, refused = yam["walls"](obj, STROKE, block)
    assert refused == {"a neighbour is where a finger has to go": 36 - len(grasps)}
    at = [math.degrees(math.atan2(g["grasp_point"]["y"], g["grasp_point"]["x"] - 0.4)) for g in grasps]
    assert 20 < len(grasps) < 36 and min(abs(a) for a in at) > 25
    found = ranked(vessel(), rim_pinches=True, obstacles_json=json.dumps(block.tolist()))
    assert found["route"] == "selected"
    assert abs(math.degrees(math.atan2(found["grasp_point"]["y"], found["grasp_point"]["x"] - 0.4))) > 25


def test_a_solid_object_gets_no_rim_pinch():
    rng = np.random.default_rng(2)
    a, up = rng.uniform(0, 2 * math.pi, 400), rng.uniform(0, 1, 400)
    r = 0.037 * np.sqrt(1 - up**2)
    ball = np.column_stack([0.4 + r * np.cos(a), r * np.sin(a), 0.037 + 0.037 * up])
    plain = ranked(ball, height=0.074, half=0.037)
    with_rims = ranked(ball, height=0.074, half=0.037, rim_pinches=True)
    assert plain["route"] == "selected" and plain == with_rims


def test_a_tube_too_narrow_for_a_finger_is_pinched_whole():
    tube = vessel(radius=0.012, wall=0.003, height=0.06, floor=0.004, slope=0.0)
    found = ranked(tube, half=0.012, height=0.06, rim_pinches=True)
    assert found["route"] == "selected"
    assert all("kind" not in row for row in json.loads(found["candidates_json"]))
    assert found == ranked(tube, half=0.012, height=0.06)


def test_a_plate_is_too_shallow_for_a_finger_inside():
    plate = vessel(radius=0.1, wall=0.012, height=0.018, floor=0.008, slope=1.0)
    found = ranked(plate, half=0.1, height=0.018, rim_pinches=True)
    assert found["route"] == "none_reachable"
    assert "does not fit" in found["reason"]


def test_a_cup_within_the_stroke_keeps_both_kinds():
    cup = vessel(radius=0.035, wall=0.004, height=0.09, floor=0.006, slope=0.05)
    grasps, _ = yam["propose"](
        {**yam["describe"](cup, {"center": {"x": 0.4, "y": 0.0, "z": 0.045}, "extent": {}}, 0.0), "rims": True},
        STROKE,
        np.zeros((0, 3)),
    )
    kinds = {grasp.get("kind", "whole") for grasp in grasps}
    assert kinds == {"rim", "whole"}
