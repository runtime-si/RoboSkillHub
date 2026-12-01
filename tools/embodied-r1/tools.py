"""embodied-r1 tool bundle -- embodied pointing and step checking with Embodied-R1.5 (or Embodied-R1-3B).

Embodied-R1.5 (Yuan et al., 2026; https://huggingface.co/IffYuan/Embodied-R1.5, Apache-2.0, built on
Qwen3-VL-8B-Instruct) answers inside ``<answer>...</answer>``; points are ``[{"point_2d": [x, y]}]`` on a
0-1000 grid over the image. Embodied-R1-3B (Yuan et al., ICLR 2026; https://github.com/pickxiguapi/Embodied-R1
at 41c4f683db87, Apache-2.0 code) answers ``<point>[[x, y], ...]</point>`` in pixels of the processor's
resized image.

Adapted from Embodied-R1 (Apache-2.0): the REG / OFG / RRG / VTG prompt templates of
``inference_example.py`` (``CONF_MODE``) and the point parser of ``eval/hf_inference_where2place.py``
(``parse_points_from_output``). Changed: the parser also reads R1.5's ``point_2d`` JSON, points are mapped
back to frame pixels, the model is loaded lazily through ``AutoModelForImageTextToText`` (R1.5's model card),
and ``query`` / ``query_yes_no`` expose the step-checking questions as plain VQA.

The model loads lazily on first call; importing this module never pulls torch / transformers. Knobs via env:

- ``GAP_EMBODIED_R1_MODEL``  -- one of ``MODELS`` (pinned revision) or a local directory
  (default ``IffYuan/Embodied-R1.5``).
- ``GAP_EMBODIED_R1_DEVICE`` -- torch device (default ``cuda``).
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from typing import Any, TypedDict

import numpy as np
from gap_core.errors import PerceptionFailed, ToolError
from gap_core.tools import tool

logger = logging.getLogger(__name__)

#: Hugging Face repo -> the commit the bundle loads.
MODELS = {
    "IffYuan/Embodied-R1.5": "c6765aae9ff10325b1764d45b8682e6cccaacad8",
    "IffYuan/Embodied-R1-3B-v1": "4dfe26d16f26989a9c4595f22a5a5e5bb502ab0d",
}
DEFAULT_MODEL = "IffYuan/Embodied-R1.5"

#: R1.5 points and boxes are normalised to [0, 1000] whatever the resolution (its model card).
NORM = 1000.0
#: Qwen2.5-VL's patch (14) x spatial merge (2): R1-3B's pixel grid unit.
QWEN25_PATCH = 14
#: Upstream's eval budget (hf_inference_where2place.py: max_pixels 3_200_000, min_pixels 256 * 28 * 28).
MAX_PIXELS = 3_200_000
MIN_PIXELS = 256 * 28 * 28
#: Long enough for the <think> block upstream asks for (its gen_args: max_new_tokens 1024, greedy).
MAX_NEW_TOKENS = 1024

_THINK = (
    "You FIRST think about the reasoning process as an internal monologue and then provide the final answer. "
    "The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags. "
)
_POINTS = (
    "The answer consists only of several coordinate points, with the overall format being: "
    "<think> reasoning process here </think><answer><point>[[x1, y1], [x2, y2], ...]</point></answer>"
)
#: Upstream's CONF_MODE templates (inference_example.py), verbatim but for the shared tails.
TEMPLATES = {
    "REG": "Provide one or more points coordinate of objects region {instruction}. "
    "The results are presented in a format <point>[[x1,y1], [x2,y2], ...]</point>. "
    + _THINK
    + _POINTS,
    "OFG": "Please provide the 2D points coordinate of the region this sentence describes: {instruction}. "
    "The results are presented in a format <point>[[x1,y1], [x2,y2], ...]</point>. "
    + _THINK
    + _POINTS,
    "RRG": "You are currently a robot performing robotic manipulation tasks. The task instruction is: "
    "{instruction}. Use 2D points to mark the target location where the object you need to manipulate in the "
    "task should ultimately be moved. " + _THINK + _POINTS,
    "VTG": "You are currently a robot performing robotic manipulation tasks. The task instruction is: "
    "{instruction}. Use 2D points to mark the manipulated object-centric waypoints to guide the robot to "
    "successfully complete the task. You must provide the points in the order of the trajectory, and the "
    "number of points must be 8. " + _THINK + _POINTS,
}
MODES = tuple(TEMPLATES)

_load_lock = threading.Lock()
_runtime: Any = None


class Point(TypedDict):
    pixel_x: float
    pixel_y: float
    label: str


class PointResult(TypedDict):
    pixel_x: float  # first point (gemini-er.point's shape); -1 when none
    pixel_y: float
    found: bool
    points: list[Point]
    answer: str  # the raw reply, <think> included


class QueryResult(TypedDict):
    text: str  # the <answer> body, or the whole reply when it has none
    raw: str


class YesNoResult(TypedDict):
    answer: bool
    text: str
    raw: str


# ---------------------------------------------------------------------------
# Parsing (pure)
# ---------------------------------------------------------------------------


def answer_body(text: str) -> str:
    """The last ``<answer>...</answer>`` body, else the text after ``</think>``, else the text."""
    found = re.findall(r"<answer>(.*?)</answer>", text, flags=re.S)
    if found:
        return found[-1].strip()
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].strip()
    return text.strip()


def parse_points(text: str) -> tuple[list[tuple[float, float]], str]:
    """Points in the model's own units and their kind: ``"norm1000"`` (R1.5 ``point_2d``) or ``"pixels"``
    (R1's ``<point>[[x, y], ...]</point>``, upstream's parser). Empty list when none parse."""
    body = answer_body(text)
    p2d = re.findall(r'"point_2d"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', body)
    if p2d:
        return [(float(x), float(y)) for x, y in p2d], "norm1000"
    m = re.search(r"<point>\[(.*?)\]</point>", body, flags=re.S) or re.search(
        r"<point>\[(.*?)\]</point>", text, flags=re.S
    )
    if m and m.group(1).strip():
        s = "[" + m.group(1).replace("'", '"') + "]"
        try:
            pts = json.loads(s)
            return [(float(p[0]), float(p[1])) for p in pts if len(p) == 2], "pixels"
        except (ValueError, TypeError, IndexError):
            coords = re.findall(r"\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]", s)
            return [(float(x), float(y)) for x, y in coords], "pixels"
    return [], "none"


def to_frame(
    pts: list[tuple[float, float]],
    kind: str,
    width: int,
    height: int,
    model_size: tuple[int, int] | None,
) -> list[tuple[float, float]]:
    """Map parsed points to frame pixels, clipped to the frame. ``model_size`` is the (w, h) the model saw
    (R1's pixel answers); None means the frame itself."""
    if kind == "norm1000":
        sx, sy = width / NORM, height / NORM
    elif model_size:
        sx, sy = width / model_size[0], height / model_size[1]
    else:
        sx = sy = 1.0
    return [
        (float(np.clip(x * sx, 0, width - 1)), float(np.clip(y * sy, 0, height - 1)))
        for x, y in pts
    ]


def yes_no(text: str) -> bool | None:
    """True / False from the answer body's first word; None when it is neither."""
    body = answer_body(text).strip().strip("*`'\". ").lower()
    word = re.split(r"[\s,.:;!]+", body, maxsplit=1)[0] if body else ""
    if word in ("yes", "true", "success", "succeeded", "a"):
        return True
    if word in ("no", "false", "failure", "failed", "b"):
        return False
    return None


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def _model_source() -> tuple[str, str | None]:
    name = os.environ.get("GAP_EMBODIED_R1_MODEL") or DEFAULT_MODEL
    if name in MODELS:
        return name, MODELS[name]
    if os.path.isdir(name):
        return name, None
    raise ValueError(
        f"GAP_EMBODIED_R1_MODEL must be one of {sorted(MODELS)} or a local directory, got {name!r}"
    )


class _Runtime:
    """One Embodied-R1(.5) on the device: (image, prompt) -> (reply, the (w, h) the model saw)."""

    def __init__(self, source: str, revision: str | None, device: str) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        logger.info("Loading Embodied-R1 %s@%s on %s ...", source, revision, device)
        self.processor = AutoProcessor.from_pretrained(
            source, revision=revision, max_pixels=MAX_PIXELS, min_pixels=MIN_PIXELS
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            source, revision=revision, torch_dtype=torch.bfloat16
        ).to(device)
        self.model.eval()
        self.device = device

    def generate(self, image: np.ndarray, prompt: str) -> tuple[str, tuple[int, int] | None]:
        from PIL import Image

        messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text], images=[Image.fromarray(image, "RGB")], return_tensors="pt"
        ).to(self.device)
        seen = None
        if "image_grid_thw" in inputs:
            _, gh, gw = (int(v) for v in inputs["image_grid_thw"][0])
            seen = (gw * QWEN25_PATCH, gh * QWEN25_PATCH)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        reply = self.processor.batch_decode(
            out[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )[0]
        return reply, seen


def _get_runtime() -> Any:
    global _runtime
    with _load_lock:
        if _runtime is None:
            source, revision = _model_source()
            _runtime = _Runtime(source, revision, os.environ.get("GAP_EMBODIED_R1_DEVICE", "cuda"))
        return _runtime


def weights_cached() -> bool | None:
    """Filesystem-only weight-cache probe for ``gap check`` (never downloads, never imports torch)."""
    try:
        source, revision = _model_source()
    except ValueError:
        return False
    if revision is None:
        return os.path.isfile(os.path.join(source, "config.json"))
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    try:
        return isinstance(try_to_load_from_cache(source, "config.json", revision=revision), str)
    except Exception:
        return None


def prefetch() -> None:
    """Snapshot-download the pinned weights into the HF cache (``gap skills check --download``)."""
    source, revision = _model_source()
    if revision is None:
        return
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=source, revision=revision, repo_type="model")


def _answers_norm1000() -> bool:
    """R1.5 (Qwen3-VL) answers on the 0-1000 grid whether it writes ``point_2d`` or ``<point>[[x, y]]``."""
    try:
        source, _ = _model_source()
    except ValueError:
        return False
    if source in MODELS:
        return source == "IffYuan/Embodied-R1.5"
    try:
        with open(os.path.join(source, "config.json")) as f:
            return json.load(f).get("model_type", "").startswith("qwen3")
    except (OSError, ValueError):
        return False


def _image(image: Any, name: str) -> np.ndarray:
    arr = np.ascontiguousarray(np.asarray(image))
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ToolError(f"{name}: image must be RGB uint8 [H, W, 3], got {arr.dtype} {arr.shape}")
    return arr


def _ask(image: np.ndarray, prompt: str, name: str) -> tuple[str, tuple[int, int] | None]:
    try:
        return _get_runtime().generate(image, prompt)
    except ToolError:
        raise
    except Exception as e:
        raise PerceptionFailed(f"{name}: Embodied-R1 inference failed: {e}") from e


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@tool(
    name="embodied-r1.point",
    summary="Point with Embodied-R1(.5): objects (REG), affordance regions (OFG), where to place (RRG) or an 8-point trace (VTG); pixel points.",
    tags=("perception",),
)
def point(image: np.ndarray, instruction: str, mode: str = "REG", label: str = "") -> PointResult:
    """Points for ``instruction`` in an RGB uint8 [H, W, 3] frame, in frame pixels.

    ``mode``: ``REG`` (the object an expression refers to), ``OFG`` (the part to act on: "the handle to
    pull", "where the gripper failed"), ``RRG`` (where the manipulated object should go for the task
    ``instruction``), ``VTG`` (8 object-centric waypoints). ``prompt`` is upstream's template for the mode.
    """
    name = "embodied-r1.point"
    arr = _image(image, name)
    mode = str(mode).upper()
    if mode not in TEMPLATES:
        raise ToolError(f"{name}: mode must be one of {MODES}, got {mode!r}")
    if not str(instruction).strip():
        raise ToolError(f"{name}: instruction is empty")
    reply, seen = _ask(arr, TEMPLATES[mode].format(instruction=str(instruction).strip()), name)
    raw, kind = parse_points(reply)
    if kind == "pixels" and _answers_norm1000():
        kind = "norm1000"
    H, W = arr.shape[:2]
    pts = to_frame(raw, kind, W, H, seen)
    lab = label or str(instruction)
    points = [{"pixel_x": x, "pixel_y": y, "label": lab} for x, y in pts]
    first = pts[0] if pts else (-1.0, -1.0)
    return {
        "pixel_x": first[0],
        "pixel_y": first[1],
        "found": bool(pts),
        "points": points,
        "answer": reply,
    }


@tool(
    name="embodied-r1.query",
    summary="Ask Embodied-R1(.5) a free-form question about a frame (step planning, error localisation in words); returns the <answer> body.",
    tags=("perception",),
)
def query(image: np.ndarray, prompt: str, think: bool = True) -> QueryResult:
    """``prompt`` as asked; with ``think`` the model is told to answer in <think>/<answer> tags (upstream's tail)."""
    name = "embodied-r1.query"
    arr = _image(image, name)
    if not str(prompt).strip():
        raise ToolError(f"{name}: prompt is empty")
    text = str(prompt).strip() + (" " + _THINK if think else "")
    reply, _ = _ask(arr, text, name)
    return {"text": answer_body(reply), "raw": reply}


@tool(
    name="embodied-r1.query_yes_no",
    summary="Yes/no question to Embodied-R1(.5) about a frame (did this step succeed?); coerces the answer to a bool.",
    tags=("perception",),
)
def query_yes_no(image: np.ndarray, prompt: str) -> YesNoResult:
    """``answer`` is False when the reply is neither yes nor no (``text`` says what it was)."""
    name = "embodied-r1.query_yes_no"
    arr = _image(image, name)
    text = str(prompt).strip() + " Answer yes or no. " + _THINK
    reply, _ = _ask(arr, text, name)
    v = yes_no(reply)
    return {"answer": bool(v), "text": answer_body(reply), "raw": reply}
