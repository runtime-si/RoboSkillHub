"""verifying-assembly-state-anomalydino: FakeContext tests of the patch kNN score, threshold and routing."""

from __future__ import annotations

import numpy as np
import pytest
from gap.testing import FakeContext

BUNDLE = "verifying-assembly-state-anomalydino"
G = 8


@pytest.fixture(scope="module")
def script(skills_registry):
    bundle = skills_registry.get(BUNDLE)
    assert bundle.kind == "skill"
    return bundle.canonical_scripts["score_anomaly"].module


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


BASE = _unit(np.random.default_rng(0).normal(size=(G * G, 16))).astype(np.float32)


def _frame(tag):
    im = np.zeros((32, 32, 3), np.uint8)
    im[0, 0, 0] = tag
    return im


class Encoder:
    """dinov2.embed_patches double: frame tag 0..9 is a jittered copy of BASE; tag 100+ has `tag-100` odd patches."""

    def __init__(self):
        self.calls = []

    def __call__(self, image, box=None, image_size=448):
        self.calls.append({"box": box, "image_size": image_size})
        tag = int(image[0, 0, 0])
        rng = np.random.default_rng(tag)
        p = _unit(BASE + 0.02 * rng.normal(size=BASE.shape))
        for i in range(max(0, tag - 100)):
            p[i] = _unit(rng.normal(size=16))
        return {"patches": p.astype(np.float32), "grid": [G, G], "box": [0, 0, 32, 32], "model": "fake"}


def _ctx(enc=None):
    return FakeContext({"dinov2.embed_patches": enc or Encoder()})


def test_knn_and_top_fraction(script):
    d = script.knn_distances(BASE[:3], BASE)
    assert np.allclose(d, 0.0, atol=1e-5)
    assert script.image_score(np.r_[np.zeros(99), 1.0], 0.01) == pytest.approx(1.0)
    assert script.image_score(np.r_[np.zeros(98), 1.0, 0.5], 0.02) == pytest.approx(0.75)


def test_unchanged_frame_is_normal(script):
    out = script.run(_ctx(), [_frame(1), _frame(2), _frame(3)], observation=_frame(4))
    assert out["route"] == "normal"
    assert len(out["reference_scores"]) == 3
    assert out["score"] <= out["threshold"]
    assert np.asarray(out["heatmap"]).shape == (G, G)


def test_changed_patches_are_anomalous_and_located(script):
    out = script.run(_ctx(), [_frame(1), _frame(2), _frame(3)], observation=_frame(103))
    assert out["route"] == "anomalous"
    x, y, _ = out["top_patches_px"][0]
    assert y < 32 / G  # the changed patches are the first row
    assert x < 3 * 32 / G


def test_single_reference_uses_fixed_threshold(script):
    out = script.run(_ctx(), [_frame(1)], observation=_frame(2))
    assert out["threshold"] == script.THRESHOLD and out["reference_scores"] == []
    assert out["route"] == "normal"
    out = script.run(_ctx(), [_frame(1)], observation=_frame(2), threshold=-1.0)
    assert out["route"] == "anomalous"


def test_observation_camera_and_box_are_passed(script):
    enc = Encoder()
    obs = {"cameras": [{"name": "left_wrist", "rgb": _frame(9)}, {"name": "top", "rgb": _frame(4)}]}
    ctx = FakeContext({"dinov2.embed_patches": enc, "robot.get_observation": lambda **kw: obs})
    out = script.run(ctx, [obs, obs], camera="top", box=[1, 2, 30, 31], image_size=224)
    assert out["camera"] == "top" and out["route"] == "normal"
    assert all(c["box"] == [1, 2, 30, 31] and c["image_size"] == 224 for c in enc.calls)


def test_unscorable_routes(script):
    assert script.run(_ctx(), [], observation=_frame(1))["route"] == "unscorable"
    assert script.run(_ctx(), [_frame(1)], observation={"cameras": []})["route"] == "unscorable"

    def boom(**kw):
        raise RuntimeError("cuda")

    assert script.run(_ctx(boom), [_frame(1)], observation=_frame(2))["route"] == "unscorable"
