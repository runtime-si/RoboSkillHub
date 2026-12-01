"""n3d-vlm tool bundle: N3D-VLM metric 3D grounding and spatial answers from one RGB-D frame.

Runs N3D-VLM (https://github.com/W-Ted/N3D-VLM, Apache-2.0; weights
https://huggingface.co/yuxinhk/N3D-VLM, a Qwen2.5-VL-7B fine-tune with a point
cloud encoder) through upstream's own ``demo.py`` at a pinned commit, in a
subprocess, so its two-stage inference (native 3D grounding, then spatial
reasoning conditioned on the predicted boxes) is upstream's, unchanged.

Changed from upstream (see NOTICE): the point cloud is built from the caller's
metric depth and intrinsics instead of a MoGe-2 monocular estimate, in the
layout upstream's ``get_moge_data`` writes (x left, y up, z forward, a validity
channel, intrinsics normalized by the image size); ``rerun`` (visualisation
only) is replaced by a no-op module; numpy prints scalars the 1.x way (see
``_SITECUSTOMIZE``); boxes are returned in the OpenCV camera
frame (x right, y down, z forward) in metres instead of upstream's text.

Upstream decodes with sampling (temperature 0.6, top-p 0.95, top-k 10), so
repeated calls can differ.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from gap_core.errors import ToolError
from gap_core.tools import tool

logger = logging.getLogger(__name__)

UPSTREAM_REPO = "https://github.com/W-Ted/N3D-VLM"
#: Upstream code commit (demo.py, pcd.py, the Qwen2.5-VL point-cloud model), checked 2026-11-30.
UPSTREAM_COMMIT = "17ebc91844b7b19c1343f715bb85992164e357a5"
MODEL_REPO = "yuxinhk/N3D-VLM"
#: Hub commit of the checkpoint.
MODEL_REVISION = "7970ecf8d93b1d504788dc2a4e3adeb5e8b2101a"

DEPTH_MIN_M = 0.05
DEPTH_MAX_M = 3.0
"""Depth outside this range [m] is marked invalid in the point cloud's mask channel."""

_RERUN_STUB = '''"""No-op stand-in for rerun-sdk (upstream only visualises with it)."""


class _Nop:
    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return _Nop()

    def __getattr__(self, name):
        return _Nop()


def __getattr__(name):
    return _Nop()
'''

# Upstream formats box numbers into its second-stage prompt with str(list of
# np.float64); numpy >= 2 prints those as "np.float64(0.12)" and the model's
# reasoning degrades into garbage, so the subprocess uses numpy 1.x printing.
_SITECUSTOMIZE = '''try:
    import numpy as _np

    _np.set_printoptions(legacy="1.25")
except Exception:
    pass
'''

_BOX_RE = re.compile(
    r"bbox_(\d+)=Bbox\(([^,]+),([^,]+),([^,]+),([^,]+),([^,]+),([^,]+),([^,]+),([^,)]+)\)"
)
_LENGTH_RE = re.compile(
    r"(-?\d+(?:\.\d+)?)\s*(millimet(?:er|re)s?|mm|centimet(?:er|re)s?|cm|met(?:er|re)s?|m|inch(?:es)?|in|feet|foot|ft)\b",
    re.IGNORECASE,
)
_UNIT_M = {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "in": 0.0254, "ft": 0.3048}


class Box3D(TypedDict):
    label: str
    center_m: list[float]  # [x, y, z] OpenCV camera frame
    size_m: list[float]  # upstream's (scale_x, scale_y, scale_z)
    yaw_rad: float  # upstream's angle_z
    pixel: list[float]  # [u, v] of the centre


class AskResult(TypedDict):
    answer: str
    boxes: list[Box3D]
    grounding: str
    timing: float


def _norm_unit(unit: str) -> str:
    u = unit.lower()
    if u.startswith("milli") or u == "mm":
        return "mm"
    if u.startswith("centi") or u == "cm":
        return "cm"
    if u.startswith("inch") or u == "in":
        return "in"
    if u in ("feet", "foot", "ft"):
        return "ft"
    return "m"


def parse_length_m(text: str) -> float | None:
    """The first length with a unit in *text*, in metres; a bare number is read as metres.

    Upstream's spatial-reasoning answers state lengths in metres (\"0.02 meters\").
    """
    m = _LENGTH_RE.search(text or "")
    if m:
        return float(m.group(1)) * _UNIT_M[_norm_unit(m.group(2))]
    bare = re.search(r"-?\d+(?:\.\d+)?", text or "")
    return float(bare.group(0)) if bare else None


def point_cloud(depth: np.ndarray, intrinsics: np.ndarray) -> dict[str, np.ndarray]:
    """Upstream's point-cloud npz content from metric depth: ``pcd`` [H, W, 4], ``intr``, ``mask``.

    Same layout as upstream ``get_moge_data`` writes from MoGe-2: x left, y up,
    z forward (metres), then a validity mask; ``intr`` is K with its first row
    divided by the width and its second by the height.
    """
    d = np.asarray(depth, dtype=np.float32)
    if d.ndim != 2:
        raise ToolError("n3d-vlm", f"depth must be [H, W], got shape {d.shape}")
    k = np.asarray(intrinsics, dtype=np.float64)
    h, w = d.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    mask = (np.isfinite(d) & (d > DEPTH_MIN_M) & (d < DEPTH_MAX_M)).astype(np.float32)
    z = np.where(mask > 0, d, 0.0)
    x = (u - k[0, 2]) / k[0, 0] * z
    y = (v - k[1, 2]) / k[1, 1] * z
    pts = np.stack([-x, -y, z], -1) * mask[..., None]
    intr = np.array(
        [[k[0, 0] / w, 0, k[0, 2] / w], [0, k[1, 1] / h, k[1, 2] / h], [0, 0, 1]], np.float32
    )
    pcd = np.concatenate([pts, mask[..., None]], -1).astype(np.float16)
    return {"pcd": pcd, "intr": intr, "mask": mask, "depth": d}


def parse_boxes(text: str, intrinsics: np.ndarray, image_size: tuple[int, int]) -> list[Box3D]:
    """Boxes of upstream's grounding string ``bbox_i=Bbox(label,u,v,z,yaw,sx,sy,sz)``.

    u, v are the centre normalized to the image (0..1) and z its depth [m]; the
    centre is lifted with *intrinsics* (pixel K) as upstream's ``uvz_to_xyz``.
    """
    w, h = image_size
    k = np.asarray(intrinsics, dtype=np.float64)
    boxes: list[Box3D] = []
    for m in _BOX_RE.finditer(text or ""):
        try:
            u, v, z, yaw, sx, sy, sz = (float(m.group(i)) for i in range(3, 10))
        except ValueError:
            continue
        px, py = u * w, v * h
        x = (px - k[0, 2]) / k[0, 0] * z
        y = (py - k[1, 2]) / k[1, 1] * z
        boxes.append(
            {
                "label": m.group(2).strip(),
                "center_m": [float(x), float(y), float(z)],
                "size_m": [abs(sx), abs(sy), abs(sz)],
                "yaw_rad": yaw,
                "pixel": [px, py],
            }
        )
    return boxes


def _upstream_dir() -> Path:
    src = os.environ.get("N3D_VLM_SRC")
    if src:
        return Path(src)
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "roboskillhub" / "n3d-vlm"
    repo = root / f"N3D-VLM-{UPSTREAM_COMMIT[:12]}"
    if not (repo / "demo.py").exists():
        root.mkdir(parents=True, exist_ok=True)
        tmp = root / f"clone-{os.getpid()}"
        subprocess.run(["git", "clone", "-q", UPSTREAM_REPO, str(tmp)], check=True)
        subprocess.run(["git", "-C", str(tmp), "checkout", "-q", UPSTREAM_COMMIT], check=True)
        subprocess.run(["git", "-C", str(tmp), "submodule", "update", "-q", "--init"], check=True)
        tmp.rename(repo)
    cfg = repo / "config" / "demo.yaml"
    text = cfg.read_text()
    want = f"model_name_or_path: {MODEL_REPO}"
    if want not in text:
        cfg.write_text(re.sub(r"(?m)^model_name_or_path:.*$", want, text))
    return repo


def _run_upstream(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run upstream demo.py once over *frames* ({image, depth, intrinsics, question})."""
    from huggingface_hub import snapshot_download
    from PIL import Image

    snapshot_download(MODEL_REPO, revision=MODEL_REVISION)
    repo = _upstream_dir()
    with tempfile.TemporaryDirectory(prefix="n3d-vlm-") as tmp:
        t = Path(tmp)
        (t / "stubs" / "rerun").mkdir(parents=True)
        (t / "stubs" / "rerun" / "__init__.py").write_text(_RERUN_STUB)
        (t / "stubs" / "sitecustomize.py").write_text(_SITECUSTOMIZE)
        items = []
        for i, f in enumerate(frames):
            Image.fromarray(np.asarray(f["image"], dtype=np.uint8)).save(t / f"{i}.jpg", quality=95)
            np.savez_compressed(t / f"q{i}.npz", **point_cloud(f["depth"], f["intrinsics"]))
            items.append(
                {
                    "messages": [
                        {"role": "user", "content": "<image>" + f["question"]},
                        {"role": "assistant", "content": ""},
                    ],
                    "images": [str(t / f"{i}.jpg")],
                    "points": [str(t / f"q{i}.npz")],
                    "question_type": "",
                }
            )
        (t / "questions.json").write_text(json.dumps(items))
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([str(t / "stubs"), env.get("PYTHONPATH", "")])
        cmd = [sys.executable, "demo.py", "--root_json", str(t / "questions.json"),
               "--args_output", str(t / "out"), "--save_dir_name", "n3d"]
        proc = subprocess.run(cmd, cwd=repo, env=env, capture_output=True, text=True)
        results = []
        for i in range(len(frames)):
            path = t / "out" / "n3d" / f"q{i}.json"
            if not path.exists():
                raise ToolError("n3d-vlm", f"upstream demo.py wrote no answer for question {i}: "
                                + proc.stderr[-1500:])
            results.append(json.loads(path.read_text())[0])
    return results


def _validate(image: Any, depth: Any) -> tuple[np.ndarray, np.ndarray]:
    img = np.asarray(image)
    d = np.asarray(depth)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ToolError("n3d-vlm", f"image must be RGB [H, W, 3], got shape {img.shape}")
    if d.shape != img.shape[:2]:
        raise ToolError("n3d-vlm", f"depth {d.shape} does not match the image {img.shape[:2]}")
    return img, d


@tool(
    name="n3d-vlm.ask",
    summary=(
        "Answer spatial / metric questions about one RGB-D frame with N3D-VLM (local GPU): "
        "the answer text plus the metric 3D boxes it grounded first (camera frame, metres)."
    ),
    tags=("perception", "spatial-reasoning", "3d"),
)
def ask(
    image: np.ndarray,
    depth: np.ndarray,
    intrinsics: np.ndarray,
    questions: list[str] | str,
) -> list[AskResult]:
    """Ask one or more questions about the same frame; one upstream run for all of them.

    Args:
        image: RGB uint8 [H, W, 3].
        depth: metric depth [H, W] in metres, aligned to the image.
        intrinsics: pixel pinhole K [3, 3] of the image.
        questions: e.g. "How far is the red mug from the camera?".

    Returns:
        Per question: ``answer`` (upstream's reasoning answer), ``boxes`` (the
        objects it grounded: label, centre [m] in the OpenCV camera frame, size
        [m], yaw, centre pixel), ``grounding`` (its raw box string) and
        ``timing`` (s, the whole run divided over the questions).
    """
    img, d = _validate(image, depth)
    qs = [questions] if isinstance(questions, str) else list(questions)
    if not qs:
        return []
    t0 = time.time()
    raw = _run_upstream([{"image": img, "depth": d, "intrinsics": intrinsics, "question": q} for q in qs])
    dt = (time.time() - t0) / len(qs)
    h, w = d.shape
    return [
        {
            "answer": r.get("3D Spatial Reasoning", "").strip(),
            "boxes": parse_boxes(r.get("Native 3D Grounding", ""), intrinsics, (w, h)),
            "grounding": r.get("Native 3D Grounding", ""),
            "timing": dt,
        }
        for r in raw
    ]


@tool(
    name="n3d-vlm.locate",
    summary="Metric 3D box (camera frame, metres) of a described object from one RGB-D frame via N3D-VLM.",
    tags=("perception", "3d", "grounding"),
)
def locate(image: np.ndarray, depth: np.ndarray, intrinsics: np.ndarray, query: str) -> list[Box3D]:
    """The boxes N3D-VLM grounds for *query* (its first stage); [] when it finds none."""
    return ask(image, depth, intrinsics, f"Where is the {query}?")[0]["boxes"]
