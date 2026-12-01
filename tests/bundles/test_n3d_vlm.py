"""n3d-vlm bundle: point-cloud layout, box and length parsing, with upstream's run replaced by a fake."""

from __future__ import annotations

import numpy as np
import pytest
from gap_core.errors import ToolError

K = np.array([[400.0, 0.0, 320.0], [0.0, 400.0, 240.0], [0.0, 0.0, 1.0]])
W, H = 640, 480


@pytest.fixture(scope="module")
def n3d(skills_registry):
    return skills_registry.get("n3d-vlm").tools_module


def test_point_cloud_matches_upstream_moge_layout(n3d):
    depth = np.full((H, W), 0.5, np.float32)
    depth[0, 0] = 0.0
    out = n3d.point_cloud(depth, K)
    pcd = out["pcd"].astype(np.float32)
    assert pcd.shape == (H, W, 4)
    # x left, y up, z forward: a pixel right of and below the centre has negative x and y.
    x, y, z, valid = pcd[240 + 40, 320 + 80]
    assert z == pytest.approx(0.5, abs=1e-3)
    assert x == pytest.approx(-80 / 400 * 0.5, abs=1e-3)
    assert y == pytest.approx(-40 / 400 * 0.5, abs=1e-3)
    assert valid == 1.0
    assert pcd[0, 0, 3] == 0.0 and not pcd[0, 0, :3].any()
    np.testing.assert_allclose(out["intr"][0], [400 / W, 0, 320 / W], rtol=1e-6)
    np.testing.assert_allclose(out["intr"][1], [0, 400 / H, 240 / H], rtol=1e-6)


def test_parse_boxes_lifts_centre_into_opencv_camera_frame(n3d):
    text = "bbox_0=Bbox(pen holder,0.75,0.5,0.3,0.1,0.08,0.06,0.05)\nbbox_1=Bbox(marker,0.5,0.5,0.2,0,0.12,0.02,0.02)\n"
    boxes = n3d.parse_boxes(text, K, (W, H))
    assert [b["label"] for b in boxes] == ["pen holder", "marker"]
    holder = boxes[0]
    assert holder["pixel"] == pytest.approx([480.0, 240.0])
    assert holder["center_m"] == pytest.approx([(480 - 320) / 400 * 0.3, 0.0, 0.3])
    assert holder["size_m"] == pytest.approx([0.08, 0.06, 0.05])
    assert holder["yaw_rad"] == pytest.approx(0.1)
    assert n3d.parse_boxes("no boxes here", K, (W, H)) == []


@pytest.mark.parametrize(
    "text, metres",
    [
        ("The distance is about 0.02 meters.", 0.02),
        ("roughly 20 mm", 0.020),
        ("It is 2.5 cm wide", 0.025),
        ("1 inch", 0.0254),
        ("0.31", 0.31),
        ("no number", None),
    ],
)
def test_parse_length_m(n3d, text, metres):
    got = n3d.parse_length_m(text)
    assert got == (None if metres is None else pytest.approx(metres))


def test_ask_returns_answers_and_boxes(n3d, monkeypatch):
    calls = []

    def fake_run(frames):
        calls.append(frames)
        return [
            {"Native 3D Grounding": "bbox_0=Bbox(mug,0.5,0.5,0.4,0,0.09,0.1,0.09)\n",
             "3D Spatial Reasoning": f"Answer {i}: 0.4 meters"}
            for i, _ in enumerate(frames)
        ]

    monkeypatch.setattr(n3d, "_run_upstream", fake_run)
    img = np.zeros((H, W, 3), np.uint8)
    depth = np.full((H, W), 0.4, np.float32)
    out = n3d.ask(img, depth, K, ["How far is the mug?", "How tall is the mug?"])
    assert len(calls) == 1 and [f["question"] for f in calls[0]] == ["How far is the mug?", "How tall is the mug?"]
    assert [r["answer"] for r in out] == ["Answer 0: 0.4 meters", "Answer 1: 0.4 meters"]
    assert out[0]["boxes"][0]["center_m"] == pytest.approx([0.0, 0.0, 0.4])
    boxes = n3d.locate(img, depth, K, "mug")
    assert calls[-1][0]["question"] == "Where is the mug?"
    assert boxes[0]["label"] == "mug"


def test_ask_rejects_mismatched_depth(n3d):
    with pytest.raises(ToolError):
        n3d.ask(np.zeros((H, W, 3), np.uint8), np.zeros((10, 10), np.float32), K, "q")
