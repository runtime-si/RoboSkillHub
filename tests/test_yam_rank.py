"""Rank YAM pinches on synthetic surfaces: height, middle, hand offset, reach, neighbours, history."""

import json
import math
import runpy
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).parents[1] / "skills/ranking-yam-grasps-from-points/scripts/yam_rank.py"
yam = runpy.run_path(str(SCRIPT))
STROKE = 0.094
BASE = {"x": 0.0, "y": 0.0, "z": 0.1}
RNG = np.random.default_rng(0)


class Arm:
    """Answers with the pose the arm would take. ``refuse`` names the leg that has no path."""

    def __init__(self, refuse=lambda poses: None):
        self.refuse = refuse
        self.paths = []

    def tool(self, name, **args):
        if name == "robot.grasp_frame":
            assert args.keys() == {"close_heading_deg", "tilt_deg"}
            a, t = (math.radians(args[k]) / 2 for k in ("close_heading_deg", "tilt_deg"))
            # Fingertips down, closing along the heading, then leaning about that axis.
            down = np.array([0.0, math.cos(a), math.sin(a), 0.0])
            axis = np.array([math.cos(2 * a), math.sin(2 * a), 0.0])
            q = yam["_times"](np.array([math.cos(t), *(math.sin(t) * axis)]), down)
            return {
                "rotation": dict(zip("wxyz", map(float, q), strict=True)),
                "stroke": STROKE,
                "shoulder": BASE,
            }
        assert name == "robot.check_motion_path"
        assert args.keys() == {"poses"}
        self.paths.append(args["poses"])
        leg = self.refuse(args["poses"])
        if leg is None:
            return {"reachable": True}
        return {"reachable": False, "failed_index": leg, "reason": f"leg {leg}"}


def tips(pose):
    """Where the fingertips point: outward from the arm's base, to its left, and down."""
    q = np.array([pose["rotation"][k] for k in "wxyz"])
    x, y, z = yam["_apply"](q, (0.0, 0.0, 1.0))
    a = math.atan2(pose["position"]["y"] - BASE["y"], pose["position"]["x"] - BASE["x"])
    return x * math.cos(a) + y * math.sin(a), y * math.cos(a) - x * math.sin(a), -z


def ball(x=0.4, y=0.0, radius=0.037, stretch=1.0):
    """The upper half of a round object as cameras above it see it."""
    a, up = RNG.uniform(0, 2 * math.pi, 300), RNG.uniform(0, 1, 300)
    r = radius * np.sqrt(1 - up**2)
    return np.column_stack([x + stretch * r * np.cos(a), y + r * np.sin(a), radius + radius * up])


def disc(x=0.4, y=0.0, inner=0.012, outer=0.029, top=0.013):
    a, r = RNG.uniform(0, 2 * math.pi, 300), np.sqrt(RNG.uniform(inner**2, outer**2, 300))
    return np.column_stack([x + r * np.cos(a), y + r * np.sin(a), np.full(300, top)])


def rod(x=0.4, y=0.0, length=0.18, radius=0.02, yaw=0.0):
    """A lying cylinder, its upper half seen."""
    t, a = RNG.uniform(-length / 2, length / 2, 400), RNG.uniform(0, math.pi, 400)
    side, c, s = radius * np.cos(a), math.cos(yaw), math.sin(yaw)
    return np.column_stack(
        [x + t * c - side * s, y + t * s + side * c, radius + radius * np.sin(a)]
    )


def pen(x=0.4, y=0.0, radius=0.008, top=0.12):
    """An upright cylinder, seen all round."""
    a = RNG.uniform(0, 2 * math.pi, 300)
    z = RNG.uniform(0.004, top, 300)
    return np.column_stack([x + radius * np.cos(a), y + radius * np.sin(a), z])


def rank(points, arm=None, **more):
    low, high = points.min(axis=0), points.max(axis=0)
    box = {
        "center": dict(zip("xyz", map(float, (low + high) / 2), strict=True)),
        "extent": dict(zip("xyz", map(float, (high - low) / 2), strict=True)),
        "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
    }
    given = {"support_z": 0.0, "hover_z": float(high[2]) + 0.025, "lift_z": 0.14, **more}
    return yam["run"](arm or Arm(), json.dumps(points.tolist()), box, **given)


def turn(a, b):
    return abs((a - b + 90) % 180 - 90)


def test_round_object_rests_over_the_fingers_shoulder():
    out = rank(ball())
    assert out["route"] == "selected"
    # The widest level is 37 mm up. It belongs in the recess, at least 28 mm above the tool.
    assert yam["LOWEST_M"] <= out["grasp_point"]["z"] <= 0.037 - 0.028 + 1e-6
    assert out["preshape"] == 1.0


@pytest.mark.parametrize("points", [rod(), disc()])
def test_low_objects_are_pinched_as_low_as_the_station_corrects(points):
    assert rank(points)["grasp_point"]["z"] == pytest.approx(yam["LOWEST_M"])


def test_tall_object_leaves_room_for_the_hands_body():
    z = rank(pen())["grasp_point"]["z"]
    assert 0.12 - yam["PALM_M"] < z < 0.07


@pytest.mark.parametrize("stretch", [1.0, 1.26])
def test_goes_through_the_middle_of_an_object_that_is_not_long(stretch):
    # Seen from one side only, the mean of the points is off the middle.
    points = ball(stretch=stretch)
    points = np.vstack([points, points[points[:, 1] > 0.01]])
    out = rank(points, hand_off_m=0.0)
    off = math.dist((out["grasp_point"]["x"], out["grasp_point"]["y"]), (0.4, 0.0))
    assert off < 0.004


@pytest.mark.parametrize("points", [pen(0.3, 0.25), disc(0.3, 0.25)])
def test_narrow_pads_close_along_the_way_to_the_base(points):
    # Open jaws take up an offset along the closing axis, the pads do not across it.
    bearing = math.degrees(math.atan2(0.25, 0.3))
    assert turn(rank(points)["close_heading_deg"], bearing) <= 30


def test_offset_left_across_the_pads_is_split_to_both_sides():
    aimed = yam["_aimed"]
    fit, catch, shift = aimed(0.02, (0.004, 0.004), (0.0, 1.0), 0.010)
    assert shift == pytest.approx(0.005)
    assert catch > aimed(0.02, (0.004, 0.004), (0.0, 1.0), 0.0)[1] * 0.6
    assert aimed(0.02, (0.004, 0.004), (1.0, 0.0), 0.010)[2] == 0.0
    assert aimed(0.02, (0.03, 0.03), (0.0, 1.0), 0.010)[2] == 0.0
    # The wider window wins, and no known offset means no shift.
    assert aimed(0.02, (0.015, 0.015), (0.0, 1.0), 0.010)[1] > catch
    assert aimed(0.02, (0.004, 0.004), (0.0, 1.0), 0.0)[2] == 0.0
    assert fit == pytest.approx(1.0, abs=0.01)


def test_comes_down_from_a_hand_tipped_to_the_base_only_when_low():
    low, high = rank(ball(0.3, 0.2)), rank(pen(0.3, 0.2))
    out, side, down = tips(low["hover_pose"])
    assert math.degrees(math.atan2(-out, down)) == pytest.approx(10, abs=0.1)
    assert side == pytest.approx(0, abs=1e-6)
    assert low["hover_pose"]["position"]["z"] > low["grasp_point"]["z"]
    assert tips(high["hover_pose"])[2] == pytest.approx(1)


def test_a_refused_hover_is_tipped_the_other_way():
    arm = Arm(lambda poses: 0 if tips(poses[0])[0] < 0 else None)
    out = rank(ball(), arm)
    assert out["route"] == "selected"
    assert len(arm.paths) <= 3
    assert tips(out["hover_pose"])[0] > 0


def test_a_refused_lift_and_carry_lean_outward():
    goal = {"x": 0.3, "y": 0.2, "z": 0.14}
    legs = {2: 10, 3: 25}
    arm = Arm(
        lambda poses: next(
            (i for i, least in legs.items() if tips(poses[i])[0] < math.sin(math.radians(least))),
            None,
        )
    )
    out = rank(ball(), arm, carry_point=goal)
    assert out["route"] == "selected"
    assert len(arm.paths) < 8
    assert tips(out["lift_pose"])[0] > math.sin(math.radians(9))
    assert tips(out["carry_pose"])[0] > math.sin(math.radians(24))


@pytest.mark.parametrize(("leg", "name"), list(enumerate(yam["LEGS"])))
def test_names_the_leg_that_no_grasp_gets_past(leg, name):
    arm = Arm(lambda poses: leg)
    out = rank(ball(), arm, carry_point={"x": 0.3, "y": 0.2, "z": 0.14}, max_queries=12)
    assert (out["route"], out["failed_leg"]) == ("none_reachable", name)
    assert len(arm.paths) <= 12
    assert out["reason"].endswith(f"leg {leg}")
    assert json.loads(out["candidates_json"])


def out_at(poses):
    return math.hypot(poses[1]["position"]["x"], poses[1]["position"]["y"])


def test_leans_more_rather_than_stand_at_the_edge_of_the_reach():
    def reach(poses):
        """The pen is 0.5 m out. The arm gets 2 mm further, and 12 mm when the hand leans 30 degrees."""
        upright = tips(poses[1])[2] > math.cos(math.radians(20))
        return 1 if out_at(poses) > (0.502 if upright else 0.512) else None

    out = rank(pen(0.4, 0.3), Arm(reach), hand_off_m=0.0)
    assert out["route"] == "selected"
    assert abs(out["tilt_deg"]) == 30.0
    # The answer is the pose itself, not the one further out that was asked for.
    assert math.dist([out["grasp_point"][k] for k in "xy"], (0.4, 0.3)) < 0.004


def test_takes_the_edge_of_the_reach_when_there_is_nothing_else():
    out = rank(
        pen(0.4, 0.3), Arm(lambda poses: 1 if out_at(poses) > 0.504 else None), hand_off_m=0.0
    )
    assert out["route"] == "selected"
    assert json.loads(out["candidates_json"])[0]["reachable"] is True


@pytest.mark.parametrize(("points", "most"), [(ball(), 41), (rod(radius=0.008), 41), (pen(), 54)])
def test_a_search_without_a_result_is_bounded(points, most):
    arm = Arm(lambda poses: 1)
    assert rank(points, arm)["route"] == "none_reachable"
    assert len(arm.paths) <= most


def test_the_object_is_carried_over_the_goal():
    goal = {"x": 0.3, "y": 0.2, "z": 0.14}
    out = rank(ball(), hand_off_m=0.0, carry_point=goal)
    at = out["carry_pose"]["position"]
    assert math.dist((at["x"], at["y"]), (0.3, 0.2)) < 0.01
    # Aimed outward for a hand that may be off, the object still ends in the middle of the jaws.
    out = rank(ball(), hand_off_m=0.02, carry_point=goal)
    assert out["grasp_point"]["x"] > 0.404
    at = out["carry_pose"]["position"]
    swung = math.radians(out["close_heading_deg"]) + math.atan2(0.2, 0.3) - math.atan2(0.0, 0.4)
    assert (at["x"] - 0.3) * math.cos(swung) + (at["y"] - 0.2) * math.sin(swung) == pytest.approx(
        0, abs=0.004
    )


def test_a_neighbour_leaves_no_room_for_a_finger():
    free = rank(ball(), hand_off_m=0.0)
    a = math.radians(free["close_heading_deg"])
    # A block on both sides, where the fingers of the free choice came down.
    wall = np.array(
        [
            [0.4 + side * r * math.cos(a + d), side * r * math.sin(a + d), z]
            for side in (-1, 1)
            for r in (0.045, 0.05, 0.055)
            for d in np.linspace(-0.25, 0.25, 9)
            for z in (0.01, 0.03, 0.05)
        ]
    )
    out = rank(ball(), hand_off_m=0.0, obstacles_json=json.dumps(wall.tolist()))
    assert out["route"] == "selected"
    assert turn(out["close_heading_deg"], free["close_heading_deg"]) > 20


def wall(top, gap=0.012):
    """A bowl's wall all round a pen at (0.4, 0), too near for a finger's wide part."""
    a, z = np.meshgrid(np.linspace(0, 2 * math.pi, 40), np.linspace(0.0, top, 12))
    r = 0.008 + gap
    ring = np.column_stack([0.4 + r * np.cos(a.ravel()), r * np.sin(a.ravel()), z.ravel()])
    return json.dumps(ring.tolist())


def test_above_a_rim_only_when_there_is_nothing_lower():
    points = pen()
    usual = rank(points)
    over = rank(points, obstacles_json=wall(0.075))
    assert over["route"] == "selected"
    # Above the wall, and still 30 mm under the pen's top, where it does not turn in the hand.
    assert usual["grasp_point"]["z"] + 0.012 < over["grasp_point"]["z"] <= 0.12 - 0.030 + 1e-6
    # Every usual pinch is asked for before a higher one.
    arm = Arm(lambda poses: 1 if poses[1]["position"]["z"] < 0.07 else None)
    asked = rank(points, arm)
    levels = [poses[1]["position"]["z"] for poses in arm.paths]
    assert asked["route"] == "selected"
    assert levels == sorted(levels, key=lambda z: z > 0.07) and levels[0] < 0.07 < levels[-1]
    assert rank(points, obstacles_json=wall(0.12))["route"] == "none_reachable"
    assert rank(ball(), Arm(lambda poses: 1))["route"] == "none_reachable"


def test_a_round_object_stays_near_the_middle_of_the_wide_part_too():
    out = rank(ball(0.3, 0.25, radius=0.033))
    a, b = math.radians(out["close_heading_deg"]), math.atan2(0.25, 0.3)
    # Where the hand is off its report by 0 to 10 mm towards the arm's base.
    for off in (0.0, 0.005, 0.010):
        dx = out["grasp_point"]["x"] - off * math.cos(b) - 0.3
        dy = out["grasp_point"]["y"] - off * math.sin(b) - 0.25
        assert abs(dy * math.cos(a) - dx * math.sin(a)) < yam["ROLLS_M"]


def test_nothing_fits_an_object_wider_than_the_jaws():
    out = rank(ball(radius=0.06))
    assert out["route"] == "none_reachable"
    assert "does not fit" in out["reason"]


def test_too_few_points():
    out = rank(ball()[:8])
    assert out["route"] == "none_reachable"
    assert "too few" in out["reason"]


def tried(out, outcome):
    return {
        "grasp_point": out["grasp_point"],
        "close_heading_deg": out["close_heading_deg"],
        "outcome": outcome,
    }


@pytest.mark.parametrize("outcome", ["empty", "slipped"])
def test_the_next_try_on_a_round_object_is_turned(outcome):
    first = rank(ball())
    second = rank(ball(), history_json=json.dumps([tried(first, outcome)]))
    assert second["route"] == "selected"
    assert turn(second["close_heading_deg"], first["close_heading_deg"]) >= 50


def test_repeated_empty_closings_move_over():
    # Long, so that only headings across it fit: after two misses the hand has to go elsewhere.
    points = rod(length=0.05, radius=0.02)
    history, places = [], []
    for _ in range(4):
        out = rank(points, history_json=json.dumps(history))
        assert out["route"] == "selected"
        places.append((out["grasp_point"]["x"], out["grasp_point"]["y"], out["close_heading_deg"]))
        history.append(tried(out, "empty"))
    for i, one in enumerate(places):
        for other in places[:i]:
            assert math.dist(one[:2], other[:2]) > 0.006 or turn(one[2], other[2]) > 14


def test_a_hold_is_chosen_again():
    points = ball()
    first = rank(points)
    again = rank(points, history_json=json.dumps([tried(first, "possible_hold")]))
    assert turn(again["close_heading_deg"], first["close_heading_deg"]) < 1


def test_a_prior_is_followed_where_it_fits():
    points = rod(yaw=0.4)
    grasp = {
        "offset_m": {"x": 0.03, "y": 0.0, "z": -0.016},
        "heading_from_long_axis_deg": 90.0,
        "trials": 40,
        "successes": 40,
    }
    out = rank(points, hand_off_m=0.0, prior_json=json.dumps({"grasps": [grasp]}))
    along = (out["grasp_point"]["x"] - 0.4) * math.cos(0.4) + out["grasp_point"]["y"] * math.sin(
        0.4
    )
    assert abs(along) == pytest.approx(0.03, abs=0.008)
    assert turn(out["close_heading_deg"], math.degrees(0.4) + 90) < 8
