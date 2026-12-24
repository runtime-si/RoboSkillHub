"""The visual regrasp loop: verdict on a placement, memory between visits, clearing the view, and
the parts of the pick and place skills that only the loop uses."""

import json
import math
import re
import runpy
from pathlib import Path

import numpy as np
import pytest
import yaml

pytest.importorskip("gap")

HUB = Path(__file__).parents[1]
IDENTITY = {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}


def script(skill, name):
    return runpy.run_path(str(HUB / "skills" / skill / "scripts" / f"{name}.py"))["run"]


verify = script("verifying-placement-from-rgbd", "verify_placement_rgbd")
remember = script("remembering-grasp-attempts", "remember_attempts")
clear = script("clearing-the-view-with-yam", "yam_clear_view")
grasp = script("grasping-with-yam", "yam_grasp")
place = script("placing-with-yam", "yam_place")


def point(x, y, z=0.0):
    return {"x": x, "y": y, "z": z}


# --- verifying-placement-from-rgbd


class Parked:
    """An arm whose hand is parked high over the table."""

    def __init__(self, hand=None):
        self.hand = hand or point(-0.25, -0.2, 0.2)

    def tool(self, name, **kwargs):
        if name == "robot.get_ee_pose":
            return {"pose": {"position": self.hand, "rotation": IDENTITY}}
        assert name == "robot.grasp_frame"
        return {"shoulder": point(-0.3, -0.3, 0.1)}


def seen(*looks):
    """Earlier looks, or a single one given as x, y, z."""
    return json.dumps(looks if isinstance(looks[0], tuple) else [looks])


def look(x, y, *, half=0.03, tall=0.06, arm=None, **more):
    """The verdict on a box at (x, y), beside a round 0.2 m bowl at the origin, 0.08 m tall."""
    steps = (-half, 0.0, half)
    points = [[x + a, y + b, tall] for a in steps for b in steps]
    return verify(
        arm or Parked(),
        target_obb={
            "center": point(x, y, tall / 2),
            "extent": point(half, half, tall / 2),
            "orientation": IDENTITY,
        },
        points_json=json.dumps(points),
        top_z=tall,
        support_z=0.0,
        container_obb={
            "center": point(0, 0, 0.04),
            "extent": point(0.1, 0.1, 0.04),
            "orientation": IDENTITY,
        },
        opening_center=point(0, 0, 0.08),
        rim_z=0.08,
        **more,
    )


def test_keeps_still_before_it_says_placed():
    class Waiting(Parked):
        waited = ()

        def tool(self, name, **kwargs):
            if name == "robot.wait_steps":
                self.waited += (kwargs["steps"],)
                return {}
            return super().tool(name, **kwargs)

    for x, looks, route, waited in (
        (0.01, seen(0.01, 0, 0.03), "placed", (250,)),
        (0.01, "[]", "moving", ()),
        (0.25, seen(0.25, 0, 0.03), "not_placed", ()),
    ):
        arm = Waiting()
        assert look(x, 0.0, arm=arm, looks_json=looks, hold_steps=250)["route"] == route
        assert arm.waited == waited


def test_an_object_beside_the_container_is_measured_for_the_next_attempt():
    out = look(0.25, 0.0)
    assert out["route"] == "not_placed"
    assert out["object_position"] == point(0.25, 0.0, 0.03)
    assert out["offset_m"] == pytest.approx(0.25)
    # There is room for the open hand in the middle, so it goes 3 cm below the rim.
    assert out["release_point"] == point(0, 0, pytest.approx(0.055))
    assert out["rest_z"] == 0.0
    # Held at its middle, its lower half passes 2 cm over the rim.
    assert out["lift_z"] == pytest.approx(0.08 + 0.03 + 0.02)
    assert out["carry_point"] == {**out["release_point"], "z": out["lift_z"]}


def test_a_long_object_is_let_go_from_the_height_of_the_crossing():
    out = look(0.25, 0.0, half=0.01, tall=0.12)
    assert out["release_point"] == out["carry_point"]


def test_what_stands_is_let_go_on_the_far_side_of_the_opening():
    # The shoulder is at (-0.3, -0.3), and the opening 0.1 m to each side.
    far = 0.035 / math.sqrt(2)
    at = look(0.25, 0.0, half=0.01, tall=0.12)["release_point"]
    assert (at["x"], at["y"]) == pytest.approx((far, far))
    again = look(0.25, 0.0, half=0.01, tall=0.12, choose_exit="none_reachable")
    assert (again["release_point"]["x"], again["release_point"]["y"]) == (0.0, 0.0)


def test_releases_beside_what_lies_in_the_container():
    lying = [[0.01 * i, 0.01 * j, 0.05] for i in (-2, -1, 0) for j in range(-8, 9)]
    out = look(0.3, 0.0, contents_json=json.dumps(lying))
    assert out["release_point"]["x"] > 0.02
    assert out["release_point"]["z"] >= 0.08
    assert out["rest_z"] < 0.05


def test_in_place_only_after_two_looks_agree():
    assert look(0.01, 0.0)["route"] == "moving"
    assert look(0.01, 0.0, looks_json=seen(0.03, 0, 0.03))["route"] == "moving"
    assert look(0.01, 0.0, looks_json=seen(0.011, 0, 0.03))["route"] == "placed"


def test_at_rest_where_any_earlier_look_saw_it():
    # The last look was off. An object that creeps on is never seen twice at one spot.
    off = seen((0.01, 0, 0.03), (0.025, 0, 0.03))
    assert look(0.01, 0.0, looks_json=off)["route"] == "placed"
    creeps = seen((0.01, 0, 0.04), (0.01, 0, 0.036), (0.01, 0, 0.033))
    out = look(0.01, 0.0, looks_json=creeps)
    assert out["route"] == "moving"
    assert json.loads(out["looks_json"])[-1] == [0.01, 0.0, 0.03]


@pytest.mark.parametrize(
    ("exits", "route"),
    [
        (("", ""), "placed"),  # it lay there from the start
        (("possible_hold", "released"), "placed"),
        (("possible_hold", "slipped"), "fell_in_place"),
        (("slipped", "released"), "fell_in_place"),  # that release was an earlier attempt's
    ],
)
def test_a_lost_object_in_the_container_is_not_called_placed(exits, route):
    here = seen(0.01, 0, 0.03)
    out = look(0.01, 0.0, looks_json=here, grasp_exit=exits[0], place_exit=exits[1])
    assert out["route"] == route


def test_a_grasp_of_nothing_leaves_the_placement_as_it_was():
    here = {"looks_json": seen(0.01, 0, 0.03), "place_exit": "released"}
    assert look(0.01, 0.0, grasp_exit="empty", was_put=True, **here)["route"] == "placed"
    assert look(0.01, 0.0, grasp_exit="empty", was_put=False, **here)["route"] == "fell_in_place"


def test_on_the_rim_is_not_in_place():
    assert look(0.095, 0.0, looks_json=seen(0.095, 0, 0.03))["route"] == "not_placed"


@pytest.mark.parametrize(("where", "route"), [("in", "placed"), ("rim", "not_placed")])
def test_the_locators_own_answer_comes_first(where, route):
    assert look(0.03, 0.0, looks_json=seen(0.03, 0, 0.03), where=where)["route"] == route


def test_away_is_clear_whatever_else_has_the_containers_colour():
    specks = json.dumps([[0.25, 0.01 * i, 0.03] for i in range(-3, 4)])
    more = {"goal": "outside", "looks_json": seen(0.25, 0, 0.03), "container_points_json": specks}
    assert look(0.25, 0.0, where="away", **more)["route"] == "placed"
    assert look(0.0, 0.0, where="rim", **more)["route"] == "not_placed"


def test_out_of_reach_the_release_goes_back_to_the_middle():
    lying = [[0.01 * i, 0.01 * j, 0.09] for i in (-2, -1, 0) for j in range(-8, 9)]
    more = {"contents_json": json.dumps(lying), "choose_exit": "none_reachable"}
    out = look(0.3, 0.0, **more)
    assert out["release_point"]["x"] == 0.0
    assert out["lift_z"] == pytest.approx(0.13)


def test_releases_outside_where_there_is_table():
    table = [[-0.15, -0.4], [0.5, -0.4], [0.5, 0.4], [-0.15, 0.4]]
    out = look(0.0, 0.0, goal="outside", table_json=json.dumps(table))
    assert out["release_point"]["x"] >= -0.1
    assert look(0.0, 0.0, goal="outside")["release_point"]["x"] < -0.1


def test_on_top_of_the_contents_it_may_still_slide_in():
    # The centre of a 0.2 m tall object is above the rim.
    assert look(0.03, 0.0, tall=0.2, looks_json=seen(0.04, 0, 0.1))["route"] == "moving"
    assert look(0.03, 0.0, tall=0.2, looks_json=seen(0.03, 0, 0.1))["route"] == "not_placed"


def test_outside_needs_the_whole_object_clear_and_releases_on_the_arms_side():
    inside = look(0.0, 0.0, goal="outside")
    assert inside["route"] == "not_placed"
    # The shoulder is at (-0.3, -0.3).
    assert inside["release_point"]["x"] < 0 and inside["release_point"]["y"] < 0
    assert look(0.12, 0.0, goal="outside")["route"] == "not_placed"
    assert look(0.2, 0.0, goal="outside", looks_json=seen(0.2, 0, 0.03))["route"] == "placed"


def test_clear_of_a_round_container_beside_the_corner_of_its_box():
    rim = [[0.1 * math.cos(a), 0.1 * math.sin(a), 0.08] for a in np.linspace(0, 2 * np.pi, 60)]
    more = {"goal": "outside", "looks_json": seen(0.11, 0.11, 0.03)}
    assert look(0.11, 0.11, **more)["route"] == "not_placed"
    assert look(0.11, 0.11, container_points_json=json.dumps(rim), **more)["route"] == "placed"
    more["looks_json"] = seen(0.09, 0.09, 0.03)
    assert look(0.09, 0.09, container_points_json=json.dumps(rim), **more)["route"] == "not_placed"


def test_the_objects_own_edge_seen_as_container_does_not_count_as_touching():
    rim = [[0.1 * math.cos(a), 0.1 * math.sin(a), 0.08] for a in np.linspace(0, 2 * np.pi, 60)]
    edge = [[0.08, 0.08, 0.06], [0.08, 0.11, 0.06], [0.11, 0.08, 0.055]]
    more = {"goal": "outside", "looks_json": seen(0.11, 0.11, 0.03)}
    out = look(0.11, 0.11, container_points_json=json.dumps(rim + edge), **more)
    assert out["route"] == "placed"


def test_heights_ignore_the_arms_own_hand_but_not_a_neighbour():
    hand = [[0.25 + 0.01 * i, 0.02, 0.22] for i in range(5)]
    parked = Parked(point(0.27, 0.02, 0.21))
    out = look(0.25, 0.0, arm=parked, obstacles_json=json.dumps(hand))
    assert out["hover_z"] == pytest.approx(0.09)
    assert json.loads(out["neighbours_json"]) == []
    bottle = [[0.3, 0.01 * i, 0.15] for i in range(5)]
    out = look(0.25, 0.0, obstacles_json=json.dumps(bottle))
    assert out["hover_z"] == pytest.approx(0.18)


def test_one_stray_point_does_not_raise_the_path():
    assert look(0.25, 0, obstacles_json="[[0.15, 0, 0.3]]")["lift_z"] == pytest.approx(0.13)


def test_unseen_without_points_or_opening():
    out = verify(Parked(), {}, "[]", 0.0, 0.0, {}, {}, 0.0)
    assert out["route"] == "unseen"


# --- remembering-grasp-attempts


def attempt(state, **more):
    kept = {k: state[k] for k in ("history_json", "tried", "seen_at", "hand_offset")}
    return remember(None, 2, **kept, **more)


def test_counts_attempts_and_keeps_the_history():
    state = remember(None, 2)
    assert (state["route"], state["tried"], state["history_json"]) == ("again", 0, "[]")
    state = attempt(state, object_position=point(0.1, 0))
    assert (state["route"], state["tried"]) == ("again", 1)
    tried = {"grasp_point": point(0.1, 0), "close_heading_deg": 30.0, "opening_m": 0.0}
    state = attempt(
        state,
        choose_exit="selected",
        grasp_exit="empty",
        place_exit="released",
        object_position=point(0.2, 0),
        **tried,
    )
    (row,) = json.loads(state["history_json"])
    # The place exit was left over from an earlier attempt: this grasp never held.
    assert row["outcome"] == "empty"
    assert row["object_position"] == point(0.1, 0)
    assert row["close_heading_deg"] == 30.0
    assert state["route"] == "again"
    assert attempt(state, choose_exit="none_reachable")["route"] == "spent"


def test_learns_the_hands_offset_from_a_closing_that_moved_the_object():
    """The hand stands 9 mm further along x than the arm says, and closes along x."""
    state = attempt(remember(None, 5), object_position=point(0.1, 0, 0.03))
    after = dict(
        choose_exit="selected",
        grasp_exit="slipped",
        grasp_point=point(0.1, 0, 0.02),
        hand_point=point(0.1, 0, 0.02),
        close_heading_deg=0.0,
    )
    moved = attempt(state, **after, closed_opening=0.5, object_position=point(0.109, 0.004, 0.03))
    assert moved["hand_offset"] == pytest.approx(point(0.009, 0, 0))
    # Jaws that closed on nothing, or an object that rolled away, say nothing about the hand.
    empty = attempt(state, **after, closed_opening=0.0, object_position=point(0.109, 0, 0.03))
    assert empty["hand_offset"] == point(0, 0, 0)
    rolled = attempt(state, **after, closed_opening=0.5, object_position=point(0.2, 0, 0.03))
    assert rolled["hand_offset"] == point(0, 0, 0)


# --- an arm for the three moving skills


class Arm:
    """Goes where it is sent, except that it stops ``short`` of it, and holds ``width`` of the stroke."""

    def __init__(self, at=None, *, short=(0.0, 0.0, 0.0), width=0.4, reachable=True):
        self.at = {"position": at or point(0.0, 0.0, 0.3), "rotation": IDENTITY}
        self.short, self.width, self.reachable = short, width, reachable
        self.jaws, self.moves, self.calls = 1.0, [], []

    def tool(self, name, **kwargs):
        op = name.removeprefix("robot.")
        self.calls.append((op, kwargs))
        if op == "go_to_pose":
            self.moves.append(kwargs["pose"])
            goal = kwargs["pose"]["position"]
            there = {k: goal[k] + s for k, s in zip("xyz", self.short, strict=True)}
            self.at = {**kwargs["pose"], "position": there}
            return {"pose": self.at}
        if op == "go_home":
            self.at = {"position": point(0.0, 0.0, 0.3), "rotation": IDENTITY}
            return {"pose": self.at}
        if op == "set_gripper":
            self.jaws = kwargs["position"]
            return {"position": self.jaws}
        if op == "get_gripper":
            return {"position": max(self.jaws, self.width), "measured": True}
        if op == "get_ee_pose":
            return {"pose": self.at}
        if op == "grasp_frame":
            heading, tilt = kwargs["close_heading_deg"], kwargs.get("tilt_deg", 0.0)
            return {"rotation": {**IDENTITY, "x": heading, "y": tilt}, "stroke": 0.094}
        if op == "check_motion_path":
            ok = self.reachable(kwargs["poses"]) if callable(self.reachable) else self.reachable
            return {"reachable": ok, "reason": "" if ok else "out of reach"}
        assert op in ("wait_steps", "set_motion_scale")
        return {"completed": True}


# --- clearing-the-view-with-yam


def test_goes_home_by_way_of_a_height_that_clears_things():
    arm = Arm(point(0.2, 0.1, 0.05))
    out = clear(arm, 0.12)
    assert out["route"] == "cleared" and out["still"] == 0
    assert [m["position"] for m in arm.moves] == [point(0.2, 0.1, 0.12)]


def test_an_arm_at_home_waits_between_looks_and_then_gives_up():
    waits, routes, still = [], [], 0
    for _ in range(5):
        arm = Arm()
        out = clear(arm, 0.12, still=still)
        still = out["still"]
        routes.append(out["route"])
        waits += [kwargs["steps"] for op, kwargs in arm.calls if op == "wait_steps"]
    assert routes == ["waited"] * 4 + ["already_clear"]
    assert waits == [100] * 5


# --- grasping-with-yam


PINCH = point(0.1, 0.0, 0.02)


def test_aims_again_by_what_the_descent_was_off():
    arm = Arm(short=(0.004, 0.0, 0.012))
    out = grasp(arm, PINCH, 0.0, 0.1, 0.12, support_z=0.0, arrive_m=0.003)
    again = arm.moves[2]["position"]
    assert again == pytest.approx(point(0.096, 0.0, 0.008))
    assert out["hand_point"] == pytest.approx(PINCH)


def test_the_new_aim_stays_above_the_support():
    arm = Arm(short=(0.0, 0.0, 0.015))
    grasp(arm, {**PINCH, "z": 0.008}, 0.0, 0.1, 0.12, support_z=0.0, arrive_m=0.003)
    assert min(m["position"]["z"] for m in arm.moves) == pytest.approx(0.004)


def test_closes_where_it_stands_if_the_new_aim_is_out_of_reach():
    arm = Arm(short=(0.0, 0.0, 0.012), reachable=False)
    out = grasp(arm, PINCH, 0.0, 0.1, 0.15, arrive_m=0.003)
    assert [m["position"]["z"] for m in arm.moves] == pytest.approx([0.1, 0.02, 0.15])
    assert out["route"] == "possible_hold"


def test_without_arrive_m_the_descent_is_one_move():
    arm = Arm(short=(0.0, 0.0, 0.012))
    grasp(arm, PINCH, 0.0, 0.1, 0.12)
    assert len(arm.moves) == 3


def test_a_known_hand_offset_shifts_the_commands_and_not_the_report():
    arm = Arm()
    out = grasp(arm, PINCH, 0.0, 0.1, 0.12, hand_offset=point(-0.005, -0.007, 0.0))
    assert arm.moves[1]["position"] == pytest.approx(point(0.105, 0.007, 0.02))
    assert out["hand_point"] == pytest.approx(PINCH)


def test_comes_down_from_the_hover_pose():
    tipped = {"position": point(0.2, 0.0, 0.1), "rotation": {**IDENTITY, "x": 0.1}}
    arm = Arm(point(0.0, 0.0, 0.2))
    grasp(arm, point(0.2, 0.0, 0.01), 0.0, 0.1, 0.15, hover_pose=tipped)
    assert arm.moves[0] == tipped
    assert arm.moves[1]["position"] == pytest.approx(point(0.2, 0.0, 0.01))


def test_squeezes_the_object_to_the_middle_first():
    turned = {"position": point(0.2, 0.0, 0.01), "rotation": {**IDENTITY, "x": 90.0}}
    arm = Arm(point(0.0, 0.0, 0.2))
    grasp(
        arm, point(0.2, 0.0, 0.01), 0.0, 0.1, 0.15, close_steps=1,
        centre_pose=turned, centre_opening=0.5,
    )  # fmt: skip
    assert arm.moves[1] == turned
    openings = [k["position"] for op, k in arm.calls if op == "set_gripper"]
    assert openings[:4] == [1.0, 0.5, 1.0, 0.0]


def test_pinches_where_the_squeeze_left_the_hand():
    turned = {"position": point(0.2, 0.0, 0.01), "rotation": {**IDENTITY, "x": 90.0}}
    arm = Arm(point(0.0, 0.0, 0.2), short=(0.006, 0.0, 0.0))
    grasp(
        arm, point(0.2, 0.0, 0.01), 0.0, 0.1, 0.15, close_steps=1, arrive_m=0.003,
        centre_pose=turned, centre_opening=0.5,
    )  # fmt: skip
    assert arm.moves[2]["position"] == pytest.approx(point(0.206, 0.0, 0.01))
    assert arm.moves[3]["position"]["z"] == pytest.approx(0.15)


def test_after_the_squeeze_the_object_is_in_the_middle_of_the_hand():
    turned = {"position": point(0.2, 0.0, 0.01), "rotation": {**IDENTITY, "x": 90.0}}
    more = {"object_position": point(0.206, 0.004, 0.03), "close_steps": 1}
    out = grasp(Arm(), point(0.2, 0.0, 0.01), 0.0, 0.1, 0.15, **more)
    assert out["object_offset"] == pytest.approx(point(0.006, 0.004, 0.02))
    out = grasp(
        Arm(), point(0.2, 0.0, 0.01), 0.0, 0.1, 0.15, centre_pose=turned, centre_opening=0.5, **more
    )
    assert out["object_offset"] == pytest.approx(point(0.0, 0.0, 0.02))


def test_lift_pose_replaces_the_vertical_lift():
    lift = {"position": point(0.0, 0.0, 0.2), "rotation": {**IDENTITY, "x": 0.5}}
    arm = Arm()
    out = grasp(arm, PINCH, 0.0, 0.1, 0.12, lift_pose=lift, close_steps=1)
    assert out["route"] == "possible_hold"
    assert arm.moves[-1] == lift


def test_a_failed_pick_ends_with_open_jaws():
    arm = Arm(width=0.0)
    assert grasp(arm, PINCH, 0.0, 0.1, 0.12)["route"] == "empty"
    assert arm.jaws == 1.0


# --- placing-with-yam


OPENING = point(0.2, 0.1, 0.1)


def held(**more):
    arm = Arm(point(0.0, 0.0, 0.13), **more)
    arm.jaws = 0.25
    return arm


def test_carries_with_the_first_wrist_turn_and_lean_that_reaches():
    arm = held(reachable=lambda poses: poses[-1]["rotation"]["y"] >= 20)
    out = place(arm, OPENING, 0.1, contact_opening=0.27, hang_m=0.03, close_heading_deg=40.0)
    assert out["route"] == "released"
    assert arm.moves[-1]["rotation"] == {**IDENTITY, "x": 40.0, "y": 20.0}


def test_centres_the_object_and_not_the_hand():
    arm = held()
    place(arm, OPENING, 0.1, hang_m=0.03, object_offset=point(0.01, 0.0))
    assert arm.moves[0]["position"]["x"] == pytest.approx(0.19)


def test_sets_the_object_down_where_nothing_reaches():
    arm = held(reachable=False)
    out = place(
        arm, OPENING, 0.1, contact_opening=0.27, hang_m=0.03, floor_z=0.0, close_heading_deg=0.0
    )
    assert out["route"] == "rejected"
    assert arm.moves[0]["position"] == pytest.approx(point(0.0, 0.0, 0.035))
    assert arm.jaws == 1.0


def test_a_loss_in_the_carry_ends_there():
    arm = held()
    arm.width = 0.0
    out = place(arm, OPENING, 0.1, contact_opening=0.27)
    assert (out["route"], out["lost_at"]) == ("slipped", "lift")


def test_an_unpitched_hand_goes_down_with_the_object_over_the_release():
    over = {"position": point(0.2, 0.1, 0.2), "rotation": IDENTITY}
    arm = held()
    out = place(
        arm, OPENING, 0.12, carry_pose=over, release_pose=over, close_heading_deg=0.0,
        object_offset=point(0.02, 0.01, 0.03), hang_m=0.01, floor_z=0.0,
    )  # fmt: skip
    assert out["route"] == "released"
    # The jaws centre it along their closing axis, so only the 1 cm across it counts.
    assert arm.moves[0]["position"] == pytest.approx(point(0.2, 0.09, 0.2))
    assert arm.moves[1]["position"] == pytest.approx(point(0.2, 0.09, 0.1))
    assert arm.moves[2]["position"]["z"] == pytest.approx(0.2)


def test_a_release_from_above_the_rim_ends_there():
    over = {"position": point(0.2, 0.1, 0.2), "rotation": IDENTITY}
    arm = held()
    out = place(arm, point(0.2, 0.1, 0.2), 0.12, carry_pose=over, release_pose=over)
    assert out["route"] == "released"
    assert arm.moves == [over]


def test_full_poses_replace_the_crossing_and_the_descent():
    carry = {"position": point(0.2, 0.1, 0.2), "rotation": {**IDENTITY, "x": 0.6}}
    down = {"position": point(0.2, 0.1, 0.15), "rotation": {**IDENTITY, "x": 0.2}}
    arm = held()
    out = place(arm, OPENING, 0.1, carry_pose=carry, release_pose=down)
    assert out["route"] == "released"
    assert arm.moves[:2] == [carry, down]


# --- the recipe


def recipe():
    text = (HUB / "recipes/pick-place-with-visual-regrasp/RECIPE.md").read_text()
    _, head, body = text.split("---", 2)
    wiring = json.loads(re.search(r"```json wiring\n(.*?)```", body, re.S)[1])
    return yaml.safe_load(head)["recipe"], wiring


def contract(skill):
    text = (HUB / "skills" / skill / "SKILL.md").read_text()
    return yaml.safe_load(text.split("---", 2)[1])["gap"]


def test_every_exit_of_every_skill_leads_somewhere():
    topology, _ = recipe()
    for name, spec in topology["nodes"].items():
        if "skill" in spec:
            routes = topology["routes"][name]
            assert routes.keys() == contract(spec["skill"])["exit_conditions"].keys(), name
            assert set(routes.values()) <= topology["nodes"].keys()


def test_every_wired_input_and_output_exists():
    topology, wiring = recipe()
    skills = {n: s["skill"] for n, s in topology["nodes"].items() if "skill" in s}
    assert wiring.keys() == skills.keys()
    for name, passed in wiring.items():
        gap = contract(skills[name])
        assert gap["required_inputs"].keys() <= passed.keys(), name
        ((_, path),) = gap["canonical_scripts"][0].items()
        run = script(skills[name], Path(path).stem)
        accepted = run.__code__.co_varnames[1 : run.__code__.co_argcount]
        assert passed.keys() <= set(accepted), name
        for value in passed.values():
            if isinstance(value, dict) and "$ref" in value:
                node, output = value["$ref"].split(".")
                known = (
                    topology["inputs"]
                    if node == "in"
                    else contract(skills[node])["produces_outputs"]
                )
                assert output in known or output == "_exit", value


def test_the_first_visit_finds_every_input():
    """A ``$ref`` to a node that has not run falls back to the latest output of the input's name."""
    topology, wiring = recipe()
    skills = {n: s["skill"] for n, s in topology["nodes"].items() if "skill" in s}
    start = topology["start"]
    before = {n: set(skills) - {n} for n in skills} | {start: set()}
    for _ in skills:
        for name in skills.keys() - {start}:
            into = [n for n, routes in topology["routes"].items() if name in routes.values()]
            before[name] = set.intersection(*(before[n] | {n} for n in into)) - {name}
    for name, passed in wiring.items():
        given = set().union(*(contract(skills[n])["produces_outputs"] for n in before[name]))
        for key, value in passed.items():
            node = (
                value["$ref"].split(".")[0] if isinstance(value, dict) and "$ref" in value else ""
            )
            if value is None or (node in skills and node not in before[name]):
                assert key in given, (name, key)


def test_only_a_placement_ends_well():
    topology, _ = recipe()
    ends = {name: spec["end"] for name, spec in topology["nodes"].items() if "end" in spec}
    assert [name for name, status in ends.items() if status == "success"] == ["placed"]
    into = [(n, e) for n, r in topology["routes"].items() for e, to in r.items() if to == "placed"]
    assert into == [("check", "placed")]
