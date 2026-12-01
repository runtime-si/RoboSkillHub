"""samurai tool bundle -- single-object video tracking with SAM 2.1 plus SAMURAI's motion-aware memory.

SAMURAI (Yang et al., "SAMURAI: Adapting Segment Anything Model for Zero-Shot Visual Tracking with
Motion-Aware Memory", 2024; https://github.com/yangchris11/samurai at 76ba19598489, Apache-2.0) keeps SAM 2.1's
weights and changes two steps of its video predictor: among SAM's three candidate masks it picks the one
maximising ``kf_score_weight * IoU(Kalman-predicted box, mask box) + (1 - w) * predicted IoU``, and it writes a
frame into the memory bank only when its mask IoU, object score and Kalman score clear thresholds. Both live in
upstream's forked ``sam2`` package (``sam2/sam2/modeling/sam2_base.py``, ``utils/kalman_filter.py``), which this
bundle installs pinned and calls as ``scripts/demo.py`` does (``build_sam2_video_predictor`` with the
``configs/samurai/`` config, ``init_state``, ``add_new_points_or_box`` on the prompt frame,
``propagate_in_video``, fp16 autocast).

Adapted from SAMURAI's ``scripts/demo.py`` (Apache-2.0, license in LICENSE.samurai). Changed: frames come in as
RGB arrays (written to a temporary JPEG folder, the input upstream's loader reads), boxes go out per frame in
tools/sam2's ``TrackResult`` shape so the two are interchangeable, and the checkpoint comes from the pinned
Hugging Face snapshot instead of a local download script. Tracking is forward only from ``prompt_frame``: the
Kalman filter is causal.

The model loads lazily on first call; importing this module never pulls torch. Knobs via env:

- ``GAP_SAMURAI_MODEL``  -- ``base_plus`` (default), ``large``, ``small`` or ``tiny``.
- ``GAP_SAMURAI_DEVICE`` -- torch device (default ``cuda``).
"""

from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
from typing import Any, TypedDict

import numpy as np
from gap_core.errors import PerceptionFailed, ToolError
from gap_core.tools import tool
from gap_core.types import BoundingBox2D, Mask

logger = logging.getLogger(__name__)

#: size -> (Hugging Face repo, pinned commit, checkpoint file, SAMURAI config). Model cards: Apache-2.0.
MODELS = {
    "base_plus": (
        "facebook/sam2.1-hiera-base-plus",
        "b7320756a13354e7530a63935656d35b2f91a290",
        "sam2.1_hiera_base_plus.pt",
        "configs/samurai/sam2.1_hiera_b+.yaml",
    ),
    "large": (
        "facebook/sam2.1-hiera-large",
        "665f8e2ad61cf5f53d65644ff27c8ee525124610",
        "sam2.1_hiera_large.pt",
        "configs/samurai/sam2.1_hiera_l.yaml",
    ),
    "small": (
        "facebook/sam2.1-hiera-small",
        "ee5bba1d82bb8749febdf90f45e84b687142ba03",
        "sam2.1_hiera_small.pt",
        "configs/samurai/sam2.1_hiera_s.yaml",
    ),
    "tiny": (
        "facebook/sam2.1-hiera-tiny",
        "de431c4043854a71d8101e17995dfe596bf101a5",
        "sam2.1_hiera_tiny.pt",
        "configs/samurai/sam2.1_hiera_t.yaml",
    ),
}
DEFAULT_MODEL = "base_plus"
#: Upstream writes frames as JPEG for its loader; quality 95 keeps 1-2 px part edges.
JPEG_QUALITY = 95

_load_lock = threading.Lock()
_runtime: Any = None


class TrackResult(TypedDict):
    boxes: list[
        BoundingBox2D | None
    ]  # per frame; None before prompt_frame and where the mask is empty
    present: list[bool]
    confidence: list[float]  # sigmoid of the mean mask logit inside the mask; 0 where absent
    area_px: list[int]
    masks: list[Mask] | None
    prompt_frame: int
    seconds: float


def _model_key() -> str:
    key = os.environ.get("GAP_SAMURAI_MODEL") or DEFAULT_MODEL
    if key not in MODELS:
        raise ValueError(f"GAP_SAMURAI_MODEL must be one of {sorted(MODELS)}, got {key!r}")
    return key


class _Runtime:
    """Upstream's SAMURAI video predictor; frames in, (mask bool [H, W], mean logit) per frame out."""

    def __init__(self, key: str, device: str) -> None:
        import torch
        from huggingface_hub import hf_hub_download
        from sam2.build_sam import build_sam2_video_predictor

        repo, rev, fname, cfg = MODELS[key]
        ckpt = hf_hub_download(repo, fname, revision=rev)
        logger.info("Loading SAMURAI %s (%s@%s) on %s ...", cfg, repo, rev, device)
        self.torch = torch
        self.device = device
        self.predictor = build_sam2_video_predictor(cfg, ckpt, device=device)

    def clip(
        self, frames: list[np.ndarray], start: int, box: list[float]
    ) -> list[tuple[np.ndarray, float]]:
        from PIL import Image

        torch = self.torch
        with tempfile.TemporaryDirectory(prefix="samurai-") as d:
            for i, f in enumerate(frames[start:]):
                Image.fromarray(f, "RGB").save(
                    os.path.join(d, f"{i:06d}.jpg"), quality=JPEG_QUALITY
                )
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                state = self.predictor.init_state(d, offload_video_to_cpu=True)
                self.predictor.add_new_points_or_box(state, box=box, frame_idx=0, obj_id=0)
                by_idx: dict[int, tuple[np.ndarray, float]] = {}
                for idx, _ids, masks in self.predictor.propagate_in_video(state):
                    logits = masks[0][0].float().cpu().numpy()
                    m = logits > 0.0
                    by_idx[int(idx)] = (m, float(logits[m].mean()) if m.any() else -10.0)
                self.predictor.reset_state(state)
        h, w = frames[0].shape[:2]
        empty = (np.zeros((h, w), bool), -10.0)
        return [by_idx.get(i, empty) for i in range(len(frames) - start)]


def _get_runtime() -> Any:
    global _runtime
    with _load_lock:
        if _runtime is None:
            _runtime = _Runtime(_model_key(), os.environ.get("GAP_SAMURAI_DEVICE", "cuda"))
        return _runtime


def weights_cached() -> bool | None:
    """Filesystem-only weight-cache probe for ``gap check`` (never downloads, never imports torch)."""
    try:
        repo, rev, fname, _ = MODELS[_model_key()]
    except ValueError:
        return False
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    try:
        return isinstance(try_to_load_from_cache(repo, fname, revision=rev), str)
    except Exception:
        return None


def prefetch() -> None:
    """Download the pinned checkpoint into the HF cache (``gap skills check --download``)."""
    from huggingface_hub import hf_hub_download

    repo, rev, fname, _ = MODELS[_model_key()]
    hf_hub_download(repo, fname, revision=rev)


def _image(image: Any, name: str) -> np.ndarray:
    arr = np.ascontiguousarray(np.asarray(image))
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ToolError(name, f"frames must be RGB uint8 [H, W, 3], got {arr.dtype} {arr.shape}")
    return arr


def _box_xyxy(box: Any, name: str, size: tuple[int, int]) -> list[float]:
    if isinstance(box, dict):
        b = [box.get("x1"), box.get("y1"), box.get("x2"), box.get("y2")]
    else:
        b = list(box) if box is not None else []
    if len(b) != 4 or any(v is None for v in b):
        raise ToolError(name, f"box must be {{x1, y1, x2, y2}} or [x1, y1, x2, y2], got {box!r}")
    x1, y1, x2, y2 = (float(v) for v in b)
    h, w = size
    x1, x2 = max(0.0, min(x1, x2)), min(float(w), max(x1, x2))
    y1, y2 = max(0.0, min(y1, y2)), min(float(h), max(y1, y2))
    if x2 - x1 < 1 or y2 - y1 < 1:
        raise ToolError(name, f"box {box!r} is empty inside the {w} x {h} frame")
    return [x1, y1, x2, y2]


def _box_of(mask: np.ndarray) -> BoundingBox2D | None:
    ys = np.flatnonzero(mask.any(axis=1))
    if len(ys) == 0:
        return None
    xs = np.flatnonzero(mask.any(axis=0))
    return {
        "x1": float(xs[0]),
        "y1": float(ys[0]),
        "x2": float(xs[-1] + 1),
        "y2": float(ys[-1] + 1),
    }


@tool(
    name="samurai.track",
    summary="Track one object forward through a recorded clip from a box (SAM 2.1 + SAMURAI's Kalman mask selection and motion-aware memory); per-frame boxes and presence, sam2.track's shape.",
    tags=("perception",),
)
def track(
    frames: list[np.ndarray],
    box: BoundingBox2D | list[float],
    prompt_frame: int = 0,
    return_masks: bool = False,
) -> TrackResult:
    """Prompt the object with ``box`` on ``frames[prompt_frame]`` and track it to the end of the clip.
    All frames RGB uint8, one size. Frames before ``prompt_frame`` get None / absent."""
    name = "samurai.track"
    if not frames:
        raise ToolError(name, "frames is empty")
    arrs = [_image(f, name) for f in frames]
    size = (int(arrs[0].shape[0]), int(arrs[0].shape[1]))
    if any((int(a.shape[0]), int(a.shape[1])) != size for a in arrs):
        raise ToolError(name, "all frames must have the same size")
    if not 0 <= prompt_frame < len(arrs):
        raise ToolError(name, f"prompt_frame {prompt_frame} is outside 0..{len(arrs) - 1}")
    b = _box_xyxy(box, name, size)
    t = time.perf_counter()
    try:
        res = _get_runtime().clip(arrs, int(prompt_frame), b)
    except Exception as e:
        raise PerceptionFailed(f"SAMURAI tracking failed: {e}") from e
    n0 = int(prompt_frame)
    boxes: list[BoundingBox2D | None] = [None] * n0
    present, conf, area = [False] * n0, [0.0] * n0, [0] * n0
    masks: list[Mask] = [np.zeros(size, np.uint8) for _ in range(n0)] if return_masks else []
    for m, c in res:
        bb = _box_of(m)
        boxes.append(bb)
        present.append(bb is not None)
        conf.append(float(1.0 / (1.0 + np.exp(-c))) if bb is not None else 0.0)
        area.append(int(m.sum()))
        if return_masks:
            masks.append(m.astype(np.uint8) * 255)
    return {
        "boxes": boxes,
        "present": present,
        "confidence": conf,
        "area_px": area,
        "masks": masks if return_masks else None,
        "prompt_frame": n0,
        "seconds": time.perf_counter() - t,
    }
