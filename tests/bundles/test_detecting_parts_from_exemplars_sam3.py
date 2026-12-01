"""detecting-parts-from-exemplars-sam3: routing over a fake sam3.detect_like; the tool's pure helpers."""

import json
from pathlib import Path

import numpy as np
import pytest
from gap.testing import FakeContext

OBS = {"cameras": [{"name": "top", "rgb": np.zeros((48, 64, 3), np.uint8)}]}


@pytest.fixture(scope="module")
def skill(skills_registry):
    return (
        skills_registry.get("detecting-parts-from-exemplars-sam3")
        .canonical_scripts["detect_like"]
        .module
    )


@pytest.fixture(scope="module")
def sam3(skills_registry):
    return skills_registry.get("sam3").tools_module


def test_found_passes_exemplars_negatives_and_floor(skill):
    calls = []

    def det(**kw):
        calls.append(kw)
        return {
            "boxes": [{"x1": 10, "y1": 10, "x2": 14, "y2": 14}],
            "scores": [0.8],
            "masks": [np.zeros((48, 64), np.uint8)],
        }

    out = skill.run(
        FakeContext({"sam3.detect_like": det, "robot.get_observation": OBS}),
        exemplar_boxes=[[1, 1, 5, 5], {"x1": 20, "y1": 20, "x2": 24, "y2": 24}],
        negative_boxes=[[30, 30, 34, 34]],
        camera="top",
        min_score=0.6,
    )
    assert out["route"] == "found" and out["count"] == 1 and out["boxes"] == [[10, 10, 14, 14]]
    kw = calls[0]
    assert kw["exemplar_boxes"] == [[1, 1, 5, 5], [20, 20, 24, 24]]
    assert kw["negative_boxes"] == [[30, 30, 34, 34]] and kw["threshold"] == 0.6
    assert kw["image"].shape == (48, 64, 3)


def test_not_found_paths(skill):
    empty = FakeContext({"sam3.detect_like": lambda **kw: {"boxes": [], "scores": [], "masks": []}})
    assert skill.run(empty, exemplar_boxes=[[0, 0, 2, 2]], observation=OBS)["route"] == "not_found"
    out = skill.run(FakeContext({}), exemplar_boxes=[[0, 0, 2, 2]], observation={"cameras": []})
    assert out["route"] == "not_found" and "no RGB" in out["reason"]

    def boom(**kw):
        raise RuntimeError("no weights")

    out = skill.run(
        FakeContext({"sam3.detect_like": boom}), exemplar_boxes=[[0, 0, 2, 2]], observation=OBS
    )
    assert out["route"] == "not_found" and "no weights" in out["reason"]
    with pytest.raises(ValueError):
        skill.run(FakeContext({}), exemplar_boxes=[], observation=OBS)


def test_min_count(skill):
    det = lambda **kw: {"boxes": [[0, 0, 1, 1]], "scores": [0.9]}  # noqa: E731
    out = skill.run(
        FakeContext({"sam3.detect_like": det}),
        exemplar_boxes=[[0, 0, 2, 2]],
        observation=OBS,
        min_count=2,
    )
    assert out["route"] == "not_found" and out["count"] == 1


def test_tool_box_conversion_and_selection(sam3):
    assert "torch" not in vars(sam3)
    cx, cy, w, h = sam3._xyxy_to_normalized_cxcywh([10, 20, 30, 60], 100, 200)
    assert (cx, cy, w, h) == pytest.approx((0.2, 0.2, 0.2, 0.2))
    assert (
        sam3._xyxy_to_normalized_cxcywh({"x1": -10, "y1": 0, "x2": 10, "y2": 10}, 20, 10)[2] == 0.5
    )
    with pytest.raises(Exception, match="empty exemplar"):
        sam3._xyxy_to_normalized_cxcywh([5, 5, 5, 9], 20, 20)
    boxes = [[0, 0, 10, 10], [50, 50, 60, 60], [20, 20, 30, 30], [1, 1, 10, 10]]
    scores = [0.95, 0.4, 0.7, 0.9]
    assert sam3._select_like(boxes, scores, [[0, 0, 10, 10]], 0.5, True, 0) == [2]
    assert sam3._select_like(boxes, scores, [[0, 0, 10, 10]], 0.5, False, 2) == [0, 3]


def test_example_routes(skills_registry):
    b = skills_registry.get("detecting-parts-from-exemplars-sam3")
    ex = json.loads((Path(b.bundle_dir) / "examples" / "canonical_subgraph.json").read_text())
    assert set(ex["exit"]["success_values"]) | {ex["on_error"]} == {"found", "not_found"}
