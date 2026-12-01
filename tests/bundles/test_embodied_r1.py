"""embodied-r1 tool (parsing, coordinates, the tools with the model faked) and
grounding-and-correcting-steps-with-embodied-r1 with FakeContext."""

from __future__ import annotations

import numpy as np
import pytest
from gap.testing import FakeContext
from gap_core.errors import ToolError

SKILL = "grounding-and-correcting-steps-with-embodied-r1"
H, W = 480, 640
RGB = np.zeros((H, W, 3), np.uint8)


@pytest.fixture(scope="module")
def r1(skills_registry):
    return skills_registry.get("embodied-r1").tools_module


@pytest.fixture(scope="module")
def check(skills_registry):
    bundle = skills_registry.get(SKILL)
    assert bundle.kind == "skill"
    return bundle.canonical_scripts["check"].module


class FakeRuntime:
    def __init__(self, reply, seen=None):
        self.reply, self.seen, self.prompts = reply, seen, []

    def generate(self, image, prompt):
        self.prompts.append(prompt)
        return self.reply, self.seen


def test_parses_r15_point_2d_on_the_1000_grid(r1):
    text = '<think>the plate is left</think><answer>```json\n[{"point_2d": [500, 250]}, {"point_2d": [10, 990]}]\n```</answer>'
    pts, kind = r1.parse_points(text)
    assert kind == "norm1000" and pts == [(500.0, 250.0), (10.0, 990.0)]
    assert r1.to_frame(pts, kind, W, H, None) == [(320.0, 120.0), (6.4, 475.2)]


def test_parses_r1_pixel_points_and_rescales_from_the_model_image(r1):
    text = "<think>..</think><answer><point>[[280, 196], [100, 50]]</point></answer>"
    pts, kind = r1.parse_points(text)
    assert kind == "pixels" and pts == [(280.0, 196.0), (100.0, 50.0)]
    out = r1.to_frame(pts, kind, W, H, (W // 2, H // 2))
    assert out == [(560.0, 392.0), (200.0, 100.0)]


def test_unparsable_and_out_of_frame(r1):
    assert r1.parse_points("<answer>I cannot see it</answer>") == ([], "none")
    pts, kind = r1.parse_points("<point>[[700, -5]]</point>")
    assert r1.to_frame(pts, kind, W, H, None) == [(W - 1.0, 0.0)]


def test_yes_no(r1):
    assert r1.yes_no("<think>it sits on the plate</think><answer>Yes</answer>") is True
    assert r1.yes_no("<answer>no, it fell</answer>") is False
    assert r1.yes_no("<answer>maybe</answer>") is None


def test_point_tool_uses_the_mode_template(r1, monkeypatch):
    rt = FakeRuntime('<answer>[{"point_2d": [250, 500]}]</answer>')
    monkeypatch.setattr(r1, "_get_runtime", lambda: rt)
    res = r1.point(image=RGB, instruction="put the brick on the plate", mode="rrg")
    assert res["found"] and (res["pixel_x"], res["pixel_y"]) == (160.0, 240.0)
    assert "target location where the object" in rt.prompts[0]
    assert "put the brick on the plate" in rt.prompts[0]
    rt.reply = "<answer>nothing</answer>"
    res = r1.point(image=RGB, instruction="x")
    assert not res["found"] and res["pixel_x"] == -1.0


def test_r15_point_tag_reply_is_on_the_1000_grid(r1, monkeypatch):
    rt = FakeRuntime("<answer><point>[[964, 452], [988, 475]]</point></answer>")
    monkeypatch.setattr(r1, "_get_runtime", lambda: rt)
    monkeypatch.delenv("GAP_EMBODIED_R1_MODEL", raising=False)
    res = r1.point(image=RGB, instruction="the orange pen cap")
    assert (res["pixel_x"], res["pixel_y"]) == pytest.approx((0.964 * W, 0.452 * H))


def test_tools_refuse_bad_input(r1):
    with pytest.raises(ToolError):
        r1.point(image=np.zeros((4, 4), np.uint8), instruction="x")
    with pytest.raises(ToolError):
        r1.point(image=RGB, instruction="x", mode="BOX")
    with pytest.raises(ToolError):
        r1.query(image=RGB, prompt=" ")


def test_query_yes_no_tool(r1, monkeypatch):
    rt = FakeRuntime("<think>gripper empty</think><answer>No</answer>")
    monkeypatch.setattr(r1, "_get_runtime", lambda: rt)
    res = r1.query_yes_no(image=RGB, prompt="Is the brick held?")
    assert res["answer"] is False and res["text"] == "No"
    assert r1.query(image=RGB, prompt="Which step next?", think=False)["text"] == "No"


def _pt(x, y):
    return {
        "found": True,
        "points": [{"pixel_x": x, "pixel_y": y, "label": ""}],
        "pixel_x": x,
        "pixel_y": y,
    }


NONE = {"found": False, "points": [], "pixel_x": -1.0, "pixel_y": -1.0}


def test_step_ok(check):
    ctx = FakeContext({"embodied-r1.query_yes_no": {"answer": True, "text": "Yes"}})
    out = check.run(ctx, step="place the brick", frame=RGB)
    assert out["route"] == "step_ok" and out["step_ok"]


def test_correction_point_from_the_camera(check):
    obs = {"cameras": [{"name": "wrist", "rgb": None}, {"name": "top", "rgb": RGB}]}
    ctx = FakeContext(
        {
            "robot.get_observation": obs,
            "embodied-r1.query_yes_no": {"answer": False, "text": "No"},
            "embodied-r1.point": [_pt(10, 20), _pt(300, 200)],
        }
    )
    out = check.run(ctx, step="place the brick on the plate", camera="top")
    assert out["route"] == "correction_point"
    assert out["error_point"] == [10.0, 20.0] and out["correction_point"] == [300.0, 200.0]


def test_error_localized_and_unresolved(check):
    ctx = FakeContext({"embodied-r1.point": [_pt(5, 6), NONE]})
    out = check.run(ctx, step="insert the peg", frame=RGB, assume_failed=True)
    assert out["route"] == "error_localized" and out["correction_point"] is None
    ctx = FakeContext({"embodied-r1.point": [NONE, NONE]})
    assert (
        check.run(ctx, step="insert the peg", frame=RGB, assume_failed=True)["route"]
        == "unresolved"
    )
    ctx = FakeContext({"robot.get_observation": {"cameras": []}})
    assert check.run(ctx, step="x")["route"] == "unresolved"
