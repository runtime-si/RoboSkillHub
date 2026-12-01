"""answering-metric-questions-with-n3d-vlm: FakeContext tests of the question, the parsing and the routing."""

from __future__ import annotations

import numpy as np
import pytest
from gap.testing import FakeContext

BUNDLE = "answering-metric-questions-with-n3d-vlm"
K = np.array([[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]])
HOLDER = "black pen holder with a grid of round holes"
MARKER = "red Expo marker lying on the table"


@pytest.fixture(scope="module")
def script(skills_registry):
    bundle = skills_registry.get(BUNDLE)
    assert bundle.kind == "skill"
    return bundle.canonical_scripts["answer_metric"].module


def _obs():
    return {
        "cameras": [
            {
                "name": "wrist",
                "rgb": np.zeros((480, 640, 3), np.uint8),
                "depth": np.full((480, 640), 0.3, np.float32),
                "intrinsics": K,
                "pose": {"position": [0, 0, 0], "quaternion": [0, 0, 0, 1]},
            }
        ],
        "arms": [],
    }


def _box(label, z):
    return {"label": label, "center_m": [0.0, 0.0, z], "size_m": [0.1, 0.1, 0.1], "yaw_rad": 0.0, "pixel": [320, 240]}


def _ctx(answer, boxes=()):
    return FakeContext(
        {
            "robot.get_observation": _obs(),
            "n3d-vlm.ask": [[{"answer": answer, "boxes": list(boxes), "grounding": "", "timing": 1.0}]],
        }
    )


def test_size_reads_the_length_in_the_answer(script):
    ctx = _ctx("The diameter of the marker is 0.017 meters.", [_box("red marker", 0.21)])
    out = script.run(ctx, "size", MARKER, dimension="diameter")
    assert out["route"] == "answered"
    assert out["value_m"] == pytest.approx(0.017)
    assert out["box"]["label"] == "red marker"
    asked = ctx.calls_to("n3d-vlm.ask")[0].kwargs
    assert asked["questions"] == [f"What is the diameter of the {MARKER} in millimeters?"]
    assert asked["depth"].shape == (480, 640)


def test_closer_maps_the_answer_to_one_of_the_two_objects(script):
    out = script.run(_ctx("The black pen holder is closer."), "closer", HOLDER, MARKER)
    assert (out["route"], out["closer"]) == ("answered", HOLDER)


@pytest.mark.parametrize(
    "answer, closer",
    [("Yes, it is in front of marker.", HOLDER), ("No, it is not.", MARKER)],
)
def test_closer_reads_n3d_yes_no_about_the_first_object(script, answer, closer):
    out = script.run(_ctx(answer), "closer", HOLDER, MARKER)
    assert out["closer"] == closer


def test_closer_falls_back_to_box_depth_when_the_answer_names_neither(script):
    ctx = _ctx("It is the left one.", [_box("pen holder", 0.30), _box("expo marker", 0.20)])
    out = script.run(ctx, "closer", HOLDER, MARKER)
    assert out["closer"] == MARKER and "depth" in out["evidence"]


def test_distance_falls_back_to_box_centres(script):
    ctx = _ctx("They are apart.", [_box("pen holder", 0.30), _box("expo marker", 0.20)])
    out = script.run(ctx, "distance", HOLDER, MARKER)
    assert out["value_m"] == pytest.approx(0.10)


def test_box_not_found_routes_not_found(script):
    out = script.run(_ctx("", [_box("table", 0.4)]), "box", HOLDER)
    assert out["route"] == "not_found" and out["box"] is None


def test_box_found(script):
    out = script.run(_ctx("", [_box("black pen holder", 0.29)]), "box", HOLDER)
    assert out["route"] == "answered" and out["box_center_m"][2] == pytest.approx(0.29)


def test_number_free_size_answer_is_not_found(script):
    out = script.run(_ctx("I cannot tell."), "size", MARKER)
    assert out["route"] == "not_found" and out["value_m"] is None


def test_bad_kind_and_missing_other(script):
    with pytest.raises(ValueError):
        script.run(_ctx("x"), "volume", MARKER)
    with pytest.raises(ValueError):
        script.run(_ctx("x"), "closer", MARKER)
