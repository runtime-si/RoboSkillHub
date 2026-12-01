"""samurai bundle: the track contract (prompt frame, boxes, absence, validation) with the predictor faked."""

from __future__ import annotations

import numpy as np
import pytest
from gap_core.errors import PerceptionFailed, ToolError

H, W = 60, 80


@pytest.fixture(scope="module")
def sam(skills_registry):
    return skills_registry.get("samurai").tools_module


class FakeRuntime:
    """The object is a 10 x 10 square moving 5 px right per frame from the prompt box; gone on frame ``gone``."""

    def __init__(self, gone=None):
        self.gone, self.calls = gone, []

    def clip(self, frames, start, box):
        self.calls.append((len(frames), start, box))
        out = []
        for i in range(len(frames) - start):
            m = np.zeros((H, W), bool)
            if i != self.gone:
                x = int(box[0]) + 5 * i
                m[int(box[1]) : int(box[1]) + 10, x : x + 10] = True
            out.append((m, 3.0 if m.any() else -10.0))
        return out


def frames(n):
    return [np.zeros((H, W, 3), np.uint8) for _ in range(n)]


def test_tracks_forward_from_the_prompt_frame(sam, monkeypatch):
    rt = FakeRuntime(gone=2)
    monkeypatch.setattr(sam, "_get_runtime", lambda: rt)
    r = sam.track(
        frames=frames(5),
        box={"x1": 10, "y1": 20, "x2": 20, "y2": 30},
        prompt_frame=1,
        return_masks=True,
    )
    assert rt.calls == [(5, 1, [10.0, 20.0, 20.0, 30.0])]
    assert r["present"] == [False, True, True, False, True]
    assert r["boxes"][0] is None and r["boxes"][3] is None
    assert r["boxes"][2] == {"x1": 15.0, "y1": 20.0, "x2": 25.0, "y2": 30.0}
    assert r["area_px"] == [0, 100, 100, 0, 100]
    assert r["confidence"][1] == pytest.approx(1 / (1 + np.exp(-3.0)))
    assert len(r["masks"]) == 5 and r["masks"][1].max() == 255 and r["prompt_frame"] == 1


def test_validation(sam, monkeypatch):
    monkeypatch.setattr(sam, "_get_runtime", lambda: FakeRuntime())
    with pytest.raises(ToolError):
        sam.track(frames=[], box=[0, 0, 5, 5])
    with pytest.raises(ToolError):
        sam.track(frames=frames(2), box=[0, 0, 5, 5], prompt_frame=2)
    with pytest.raises(ToolError):
        sam.track(frames=frames(2), box=[200, 200, 300, 300])
    with pytest.raises(ToolError):
        sam.track(
            frames=[np.zeros((H, W, 3), np.uint8), np.zeros((H + 1, W, 3), np.uint8)],
            box=[0, 0, 5, 5],
        )


def test_model_errors_are_perception_failures(sam, monkeypatch):
    class Broken:
        def clip(self, *a):
            raise RuntimeError("cuda")

    monkeypatch.setattr(sam, "_get_runtime", lambda: Broken())
    with pytest.raises(PerceptionFailed):
        sam.track(frames=frames(2), box=[0, 0, 5, 5])


def test_model_choice_is_checked(sam, monkeypatch):
    monkeypatch.setenv("GAP_SAMURAI_MODEL", "huge")
    with pytest.raises(ValueError):
        sam._model_key()
    assert sam.weights_cached() is False
