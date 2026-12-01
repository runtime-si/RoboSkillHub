# Copyright 2024 Simon Damm et al. (AnomalyDINO, https://github.com/dammsi/AnomalyDINO, Apache-2.0)
# Adapted for RoboSkillHub: the scoring of src/detection.py (1-NN cosine distance of every test
# patch to the reference patch bank, image score = mean of the top 1 % patch distances,
# src/post_eval.py mean_top1p) on numpy instead of faiss; patch tokens from the hub's dinov2 tool.
"""Few-shot "does this still look like the good state?" check: AnomalyDINO patch kNN against reference frames.

Each reference frame (the same view after the same step succeeded) is encoded by
``dinov2.embed_patches``; their patch tokens form the memory bank. Every patch of the current
frame is matched to its nearest bank patch; the cosine distance is its anomaly, the mean of the
top ``top_fraction`` of them the image score. With two or more references the threshold is set
from them (leave-one-out scores x ``loo_margin``), else ``threshold``.
"""

from __future__ import annotations

import logging
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

logger = logging.getLogger(__name__)

THRESHOLD = 0.2
"""Image score above which the frame is anomalous when fewer than two references are given."""

TOP_FRACTION = 0.01
"""Share of the most anomalous patches averaged into the image score (AnomalyDINO's mean_top1p)."""

LOO_MARGIN = 1.25
"""With >= 2 references: threshold = max leave-one-out reference score x this, floored at
``min_threshold``. The references' own spread (lighting, small camera bumps) is the nuisance
the check must accept."""

MIN_THRESHOLD = 0.05

IMAGE_SIZE = 448


class Output(TypedDict):
    route: str
    score: float
    threshold: float
    heatmap: list[list[float]]
    top_patches_px: list[list[float]]
    reference_scores: list[float]
    camera: str
    model: str


def _cameras(observation: Any) -> dict[str, dict[str, Any]]:
    cams = (observation or {}).get("cameras") or [] if isinstance(observation, dict) else []
    if isinstance(cams, dict):
        cams = [{"name": k, **v} if "name" not in v else v for k, v in cams.items()]
    return {str(c.get("name") or f"camera{i}"): c for i, c in enumerate(cams)}


def _rgb(src: Any, camera: str | None) -> tuple[np.ndarray | None, str]:
    """An RGB array from an array, a CameraFrame dict or an Observation (``camera`` or the first)."""
    if src is None:
        return None, ""
    if isinstance(src, np.ndarray):
        return (src if src.ndim == 3 else None), camera or ""
    if isinstance(src, dict) and "rgb" in src:
        return np.asarray(src["rgb"]), str(src.get("name") or camera or "")
    cams = _cameras(src)
    if not cams:
        return None, ""
    name = camera if camera in cams else next(iter(cams))
    rgb = cams[name].get("rgb")
    return (None if rgb is None else np.asarray(rgb)), name


def knn_distances(test: np.ndarray, bank: np.ndarray) -> np.ndarray:
    """Cosine distance (1 - cos) of each unit test patch to its nearest unit bank patch."""
    sim = np.asarray(test, np.float32) @ np.asarray(bank, np.float32).T
    return np.clip(1.0 - sim.max(axis=1), 0.0, 2.0)


def image_score(dist: np.ndarray, top_fraction: float = TOP_FRACTION) -> float:
    d = np.sort(np.asarray(dist, np.float64).ravel())[::-1]
    k = max(1, int(round(len(d) * top_fraction)))
    return float(d[:k].mean())


def loo_threshold(
    refs: list[np.ndarray], top_fraction: float, margin: float, floor: float
) -> tuple[float, list[float]]:
    scores = []
    for i, r in enumerate(refs):
        bank = np.concatenate([x for j, x in enumerate(refs) if j != i])
        scores.append(image_score(knn_distances(r, bank), top_fraction))
    return max(floor, max(scores) * margin), scores


def _out(route: str, **f: Any) -> Output:
    base: Output = {"route": route, "score": float("nan"), "threshold": float("nan"),
                    "heatmap": [], "top_patches_px": [], "reference_scores": [],
                    "camera": "", "model": ""}  # fmt: skip
    base.update(f)  # type: ignore[typeddict-item]
    return base


def run(
    ctx: NodeContext,
    references: list[Any],
    observation: Any = None,
    camera: str | None = None,
    box: list[float] | None = None,
    threshold: float | None = None,
    top_fraction: float = TOP_FRACTION,
    loo_margin: float = LOO_MARGIN,
    min_threshold: float = MIN_THRESHOLD,
    image_size: int = IMAGE_SIZE,
    n_top: int = 5,
) -> Output:
    """Route ``normal`` / ``anomalous`` / ``unscorable`` for the current frame against ``references``
    (RGB arrays, CameraFrames or Observations of the same camera and view)."""
    if observation is None:
        observation = ctx.tool("robot.get_observation")
    now, cam = _rgb(observation, camera)
    if now is None:
        return _out("unscorable", camera=cam)
    ref_rgbs = [r for r in (_rgb(x, cam or camera)[0] for x in references or []) if r is not None]
    if not ref_rgbs:
        return _out("unscorable", camera=cam)
    try:
        enc = [ctx.tool("dinov2.embed_patches", image=im, box=box, image_size=image_size)
               for im in [now, *ref_rgbs]]  # fmt: skip
    except Exception as e:  # noqa: BLE001 - tool failures route, they do not crash the graph
        logger.warning("anomalydino: dinov2.embed_patches failed: %s", e)
        return _out("unscorable", camera=cam)
    test = np.asarray(enc[0]["patches"], np.float32)
    refs = [np.asarray(e["patches"], np.float32) for e in enc[1:]]
    gh, gw = (int(v) for v in enc[0]["grid"])
    dist = knn_distances(test, np.concatenate(refs))
    score = image_score(dist, top_fraction)
    ref_scores: list[float] = []
    if threshold is None:
        if len(refs) >= 2:
            threshold, ref_scores = loo_threshold(refs, top_fraction, loo_margin, min_threshold)
        else:
            threshold = THRESHOLD
    heat = dist.reshape(gh, gw)
    x1, y1, x2, y2 = enc[0].get("box") or [0, 0, now.shape[1], now.shape[0]]
    order = np.argsort(dist)[::-1][:n_top]
    top = [[x1 + (i % gw + 0.5) * (x2 - x1) / gw, y1 + (i // gw + 0.5) * (y2 - y1) / gh,
            float(dist[i])] for i in order]  # fmt: skip
    return _out(
        "anomalous" if score > threshold else "normal",
        score=score, threshold=float(threshold), heatmap=heat.round(4).tolist(),
        top_patches_px=top, reference_scores=ref_scores, camera=cam,
        model=str(enc[0].get("model", "")),
    )  # fmt: skip
