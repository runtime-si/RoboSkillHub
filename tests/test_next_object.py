"""The account of several objects: who is next, what a move or a look changes, and how it ends."""

import json
import runpy
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "skills/moving-several-objects-one-at-a-time/scripts/next_object.py"
step = runpy.run_path(str(SCRIPT))["run"]
BOWL = {"name": "bowl", "kind": "container"}
ITEMS = [
    {"name": "mango", "goal": "inside", "target": {"name": "mango"}, "container": BOWL},
    {"name": "apple", "goal": "inside", "target": {"name": "apple"}, "container": BOWL},
]
AT = {"x": 0.1, "y": 0.0, "z": 0.03}


def run(items=ITEMS, said=None, **given):
    return step(None, json.dumps(items), (said or {}).get("ledger_json", ""), **given)


def states(result):
    return {row["name"]: row["status"] for row in json.loads(result["report_json"])}


def test_names_the_first_object_and_what_it_and_its_container_look_like():
    first = run()
    assert first["route"] == "left" and first["item"] == "mango" and first["subject"] == "mango#1"
    assert json.loads(first["target_json"]) == {"name": "mango"}
    assert json.loads(first["container_json"]) == BOWL
    assert first["goal"] == "inside" and first["remaining"] == 1
    assert states(first) == {"mango": "pending", "apple": "pending"}


def test_two_deliveries_then_a_look_at_the_first_then_the_end():
    first = run()
    second = run(said=first, left_exit="placed", left_position=AT)
    assert second["route"] == "left" and second["item"] == "apple" and second["subject"] == "apple#1"
    assert states(second) == {"mango": "placed", "apple": "pending"}
    third = run(said=second, left_exit="placed", left_position=AT)
    # The apple went into the bowl the mango lies in, so the mango is looked at once more.
    assert third["route"] == "look" and third["item"] == "mango"
    assert json.loads(third["target_json"]) == {"name": "mango"}
    last = run(said=third, look_exit="located", look_place="in")
    assert last["route"] == "all_placed" and last["item"] == ""
    assert states(last) == {"mango": "placed", "apple": "placed"}
    report = {row["name"]: row for row in json.loads(last["report_json"])}
    assert report["mango"]["position"] == AT and report["mango"]["seen_since"] is True


def test_without_looking_again_the_second_delivery_ends_the_run():
    first = run(look_again=False)
    second = run(said=first, look_again=False, left_exit="placed")
    third = run(said=second, look_again=False, left_exit="placed")
    assert third["route"] == "all_placed"


def test_an_object_that_was_pushed_out_is_moved_again():
    first = run()
    second = run(said=first, left_exit="placed")
    third = run(said=second, left_exit="fell_in_place")
    assert states(third) == {"mango": "placed", "apple": "dropped_in"}
    fourth = run(said=third, look_exit="located", look_place="beside")
    assert fourth["route"] == "left" and fourth["item"] == "mango" and fourth["subject"] == "mango#2"
    fifth = run(said=fourth, left_exit="placed")
    # Now the apple may have been pushed.
    assert fifth["route"] == "look" and fifth["item"] == "apple"
    assert run(said=fifth, look_exit="located", look_place="in")["route"] == "all_placed"


def test_a_delivered_object_that_is_hidden_stays_delivered_and_says_so():
    first = run()
    second = run(said=first, left_exit="placed")
    third = run(said=second, left_exit="placed")
    last = run(said=third, look_exit="not_found")
    assert last["route"] == "all_placed"
    report = {row["name"]: row for row in json.loads(last["report_json"])}
    assert report["mango"]["status"] == "placed" and report["mango"]["seen_since"] is False


def test_a_failed_move_lets_the_others_go_first_and_is_tried_once_more():
    first = run()
    second = run(said=first, left_exit="out_of_attempts", left_reason="nothing held")
    assert second["route"] == "left" and second["item"] == "apple"
    third = run(said=second, left_exit="placed")
    assert third["item"] == "mango" and third["subject"] == "mango#2"
    last = run(said=third, left_exit="no_next_step")
    assert last["route"] == "some_left"
    assert states(last) == {"mango": "left", "apple": "placed"}
    report = {row["name"]: row for row in json.loads(last["report_json"])}
    assert report["mango"]["turns"] == 2 and report["mango"]["last"]["ended"] == "no_next_step"


def test_each_object_goes_to_the_arm_it_names():
    items = [{**ITEMS[0], "arm": "left"}, {**ITEMS[1], "arm": "right"}]
    first = run(items)
    second = run(items, said=first, left_exit="placed", right_exit="out_of_attempts")
    assert first["route"] == "left" and second["route"] == "right" and second["item"] == "apple"
    # Only the arm that moved counts: the mango is in place whatever the other arm last said.
    assert states(second)["mango"] == "placed"
    third = run(items, said=second, left_exit="placed", right_exit="placed")
    assert states(third)["apple"] == "placed"


def test_a_second_turn_goes_to_the_next_arm_named():
    items = [{**ITEMS[0], "arm": ["right", "left"]}, {**ITEMS[1], "arm": ["left", "right"]}]
    first = run(items)
    assert first["route"] == "right" and first["item"] == "mango"
    second = run(items, said=first, right_exit="out_of_attempts", right_reason="none reachable")
    assert second["route"] == "left" and second["item"] == "apple"
    third = run(items, said=second, left_exit="placed")
    assert third["route"] == "left" and third["item"] == "mango" and third["subject"] == "mango#2"
    fourth = run(items, said=third, left_exit="placed")
    assert fourth["route"] == "look" and fourth["item"] == "apple"


def test_an_arm_that_is_neither_is_refused():
    with pytest.raises(ValueError):
        run([{**ITEMS[0], "arm": "middle"}, ITEMS[1]])
    with pytest.raises(ValueError):
        run([{**ITEMS[0], "arm": ["left", "up"]}, ITEMS[1]])


def test_outside_is_in_place_beside_or_away():
    items = [
        {**ITEMS[0], "goal": "outside"},
        {**ITEMS[1], "goal": "outside"},
    ]
    first = run(items)
    second = run(items, said=first, left_exit="placed")
    third = run(items, said=second, left_exit="placed")
    assert third["route"] == "look"
    assert run(items, said=third, look_exit="located", look_place="away")["route"] == "all_placed"
    assert run(items, said=third, look_exit="located", look_place="in")["item"] == "mango"


def test_the_outputs_a_graph_reads_back_are_always_there_and_empty():
    first = run()
    for key in ("left_exit", "right_exit", "look_exit", "look_place", "left_reason", "right_reason", "look_reason"):
        assert first[key] == ""
    assert first["left_position"] == {} and first["right_position"] == {}


@pytest.mark.parametrize(
    "items",
    [
        [],
        [ITEMS[0], ITEMS[0]],
        [{"name": "", "target": {}, "container": {}}],
        [{**ITEMS[0], "goal": "under"}],
        [{"name": "mango", "goal": "inside", "target": "mango", "container": BOWL}],
    ],
)
def test_a_malformed_list_is_refused(items):
    with pytest.raises(ValueError):
        run(items)
