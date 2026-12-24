"""Check the hand-offset search after grasps that shut on nothing."""

import json
import runpy

from conftest import REPO

from roboskillhub.catalog import load_catalog

search = runpy.run_path(
    str(REPO / "skills/searching-around-an-empty-grasp/scripts/search_offset.py")
)["run"]
AT = {"x": 0.1, "y": 0.2, "z": 0.03}
ZERO = {"x": 0.0, "y": 0.0, "z": 0.0}


def attempt(outcome, at=AT, heading=0.0, z=0.05):
    point = {"x": at["x"], "y": at["y"], "z": z}
    return {"outcome": outcome, "object_position": at, "close_heading_deg": heading, "grasp_point": point}


def mm(offset):
    return [round(1000 * offset[k]) for k in "xyz"]


def follow(outcomes, now=AT, offset=ZERO, **given):
    """Run the loop over ``outcomes`` and return every answer."""
    history, state, said = [], "{}", []
    for outcome in outcomes:
        history.append(outcome if isinstance(outcome, dict) else attempt(outcome))
        out = search(None, json.dumps(history), offset, now, search_json=state, **given)
        offset, state = out["hand_offset"], out["search_json"]
        said.append(out)
    return said


def test_bundle_is_in_the_catalog():
    bundle = load_catalog(REPO).bundles["searching-around-an-empty-grasp"]
    assert bundle.kind == "skill"


def test_without_a_new_attempt_nothing_changes():
    out = search(None, "[]", {"x": 0.001, "y": 0.0, "z": 0.0}, AT)
    assert out["route"] == "unchanged"
    assert mm(out["hand_offset"]) == [1, 0, 0]
    again = search(None, json.dumps([attempt("empty")]), ZERO, AT, search_json=json.dumps({"judged": 1}))
    assert again["route"] == "unchanged"


def test_probes_go_down_then_to_each_side_and_end_where_they_began():
    said = follow(["empty"] * 7)
    assert [out["route"] for out in said] == ["probe"] * 6 + ["exhausted"]
    assert [mm(out["hand_offset"]) for out in said] == [
        [0, 0, 10],
        [0, 10, 0],
        [0, -10, 0],
        [0, 0, 20],
        [0, 10, 10],
        [0, -10, 10],
        [0, 0, 0],
    ]


def test_across_follows_the_closing_heading():
    said = follow([attempt("empty", heading=90.0)] * 2)
    assert mm(said[1]["hand_offset"]) == [-10, 0, 0]


def test_a_touch_keeps_the_offset_and_the_next_search_starts_from_it():
    said = follow(["empty", "slipped", "empty"])
    assert [out["route"] for out in said] == ["probe", "measured", "probe"]
    assert mm(said[1]["hand_offset"]) == [0, 0, 10]
    assert mm(said[2]["hand_offset"]) == [0, 0, 20]


def test_an_object_that_moved_was_touched():
    moved = {"x": AT["x"] + 0.03, "y": AT["y"], "z": AT["z"]}
    (out,) = follow(["empty"], now=moved)
    assert out["route"] == "measured"
    assert mm(out["hand_offset"]) == [0, 0, 0]


def test_a_rejected_probe_is_skipped_and_a_rejected_grasp_alone_is_not_judged():
    said = follow(["empty", "rejected"])
    assert [out["route"] for out in said] == ["probe", "probe"]
    assert mm(said[1]["hand_offset"]) == [0, 10, 0]
    (alone,) = follow(["rejected"])
    assert alone["route"] == "unchanged"


def test_an_empty_grasp_without_both_looks_is_not_judged():
    (out,) = follow([{"outcome": "empty", "object_position": {}, "close_heading_deg": 0.0}])
    assert out["route"] == "unchanged"


def test_across_first_tries_each_side_before_going_down():
    said = follow(["empty"] * 5, order="across_first", step_m=0.006)
    assert [mm(out["hand_offset"]) for out in said] == [
        [0, 6, 0],
        [0, -6, 0],
        [0, 12, 0],
        [0, 0, 6],
        [0, 6, 6],
    ]


def test_the_first_step_across_is_on_the_side_the_hand_is_thought_to_be():
    base_ward = {"x": 0.0, "y": -1.0, "z": 0.0}
    said = follow(["empty"] * 2, order="across_first", toward=base_ward)
    assert [mm(out["hand_offset"]) for out in said] == [[0, -10, 0], [0, 10, 0]]
    same_side = follow(["empty"], order="across_first", toward={"x": 0.3, "y": 0.004, "z": 0.0})
    assert mm(same_side[0]["hand_offset"]) == [0, 10, 0]


def test_an_order_can_be_given_as_a_list():
    said = follow(["empty"] * 3, order="[[1, 0], [2, 0]]", step_m=0.005)
    assert [out["route"] for out in said] == ["probe", "probe", "exhausted"]
    assert [mm(out["hand_offset"]) for out in said] == [[0, 5, 0], [0, 10, 0], [0, 0, 0]]


def test_an_unknown_order_is_named():
    import pytest

    with pytest.raises(ValueError, match="down_first, across_first"):
        follow(["empty"], order="sideways")
