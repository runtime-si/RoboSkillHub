"""The loop's memory when one graph moves several objects one after another."""

import json
import runpy
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "skills/remembering-grasp-attempts/scripts/remember_attempts.py"
remember = runpy.run_path(str(SCRIPT))["run"]
ATTEMPT = {
    "choose_exit": "selected",
    "grasp_exit": "empty",
    "grasp_point": {"x": 0.1, "y": 0.0, "z": 0.02},
    "close_heading_deg": 30.0,
}
LEARNED = {"x": 0.004, "y": -0.007, "z": 0.0}


def test_without_a_subject_the_memory_is_as_before():
    first = remember(None, 3, **ATTEMPT, tried=1, hand_offset=LEARNED)
    assert first["tried"] == 2 and first["subject_was"] == ""
    assert len(json.loads(first["history_json"])) == 1
    assert first["hand_offset"] == LEARNED


def test_the_same_subject_keeps_its_history():
    first = remember(None, 3, **ATTEMPT, tried=1, subject="mango#1", subject_was="mango#1")
    second = remember(
        None, 3, **ATTEMPT, tried=first["tried"], history_json=first["history_json"],
        subject="mango#1", subject_was=first["subject_was"],
    )  # fmt: skip
    assert second["tried"] == 3 and len(json.loads(second["history_json"])) == 2
    assert second["subject_was"] == "mango#1"


def test_a_new_subject_starts_again():
    old = json.dumps([{"grasp_point": {"x": 0.1, "y": 0.0, "z": 0.02}, "outcome": "empty"}] * 3)
    result = remember(
        None, 3, history_json=old, tried=3, seen_at={"x": 0.1, "y": 0.0, "z": 0.02},
        hand_offset=LEARNED, subject="red_apple#1", subject_was="mango#1",
        start_offset={"x": 0.001, "y": 0.0, "z": 0.0},
    )  # fmt: skip
    assert result["route"] == "again" and result["tried"] == 1
    assert json.loads(result["history_json"]) == []
    assert result["hand_offset"] == {"x": 0.001, "y": 0.0, "z": 0.0}
    assert result["subject_was"] == "red_apple#1"


def test_a_new_subject_without_a_starting_offset_starts_from_none():
    result = remember(None, 3, tried=2, hand_offset=LEARNED, subject="b#1", subject_was="a#1")
    assert result["hand_offset"] == {"x": 0.0, "y": 0.0, "z": 0.0}


def test_the_last_attempt_of_the_old_subject_is_not_entered_for_the_new_one():
    result = remember(None, 3, **ATTEMPT, tried=2, subject="b#1", subject_was="a#1")
    history = json.loads(result["history_json"])
    # The attempt given with a new subject is the new subject's own first entry.
    assert len(history) == 1 and result["tried"] == 1
