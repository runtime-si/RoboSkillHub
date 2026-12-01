"""pointnetgpd tool bundle: 6-DoF parallel-jaw grasps scored from the points between the fingers.

PointNetGPD (Liang et al., "PointNetGPD: Detecting Grasp Configurations from
Point Sets", ICRA 2019, https://arxiv.org/abs/1809.06267), code and the
pretrained ``pointnetgpd_3class.model`` from
https://github.com/lianghongzhuo/PointNetGPD (MIT, Copyright (c) 2018 Hongzhuo
Liang). The checkpoint is downloaded from that repository at a pinned commit on
first use and checked against its SHA-256.

Adapted from lianghongzhuo/PointNetGPD at commit 23d93922 (MIT):

- ``PointNetGPD/model/pointnet.py`` (``STN3d``, ``PointNetfeat``,
  ``PointNetCls``): copied, layers unchanged so the pickled model loads.
- ``dex-net/apps/kinect2grasp.py`` (``check_collision_square``,
  ``collect_pc``, the voting loop): the hand frame (x = approach, y = closing
  axis, z = minor axis), the points of the closing region as the network input
  (500 points resampled, 10 votes, the mean "good" (class 2) probability of
  the votes that agree with the majority). Changed: the closing region and the
  finger / palm collision boxes are the caller's hand (``gripper``, required),
  not the Robotiq-85's the network was trained with (see SKILL.md).
- ``dex-net/src/dexnet/grasping/grasp_sampler.py`` (``GpgGraspSampler``):
  candidates from a surface point's normal and its principal curvature axis,
  rotated about the closing axis and backed off along the approach until the
  hand is collision free. Changed: numpy only (no python-pcl), the rotations
  are restricted to approaches within ``max_tilt_deg`` of straight down (a
  table pick), and a table plane check is added.

Importing this module never imports torch; ``score="geometry"`` never loads it.
Knobs via env: ``GAP_POINTNETGPD_DEVICE`` (default ``cpu``),
``GAP_POINTNETGPD_CHECKPOINT_PATH`` (a local model file),
``GAP_POINTNETGPD_CACHE`` (default ``~/.cache/roboskillhub/pointnetgpd``).
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import pickle
import threading
import urllib.request
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from gap_core.errors import ToolError
from gap_core.tools import tool

logger = logging.getLogger(__name__)

UPSTREAM_COMMIT = "23d939228db07c34923104f7f66b2b5cce6dcf51"
CHECKPOINT_URL = (
    f"https://raw.githubusercontent.com/lianghongzhuo/PointNetGPD/{UPSTREAM_COMMIT}"
    "/data/pointnetgpd_3class.model"
)
CHECKPOINT_SHA256 = "5b7dea7f269c6345cb2ed862449c257fffa6dc6ffc459f1ec9b853971b035d61"

#: Fingertip footprint when ``gripper`` states none (the i2rt linear_4310 blade at its
#: tip: 15.5 mm across, 3.9 mm along the closing axis). The opening, finger length and
#: palm depth have no default: they are the robot's (``REQUIRED_GRIPPER``).
FINGER_DEFAULTS: dict[str, float] = {"finger_width": 0.0155, "finger_thickness": 0.0039}
REQUIRED_GRIPPER = ("max_opening", "finger_length", "palm_depth")

#: Upstream's network input size, vote count and the fewest points it sends
#: (kinect2grasp.py: input_points_num 500, repeat 10, minimal_points 20).
NUM_POINTS = 500
REPEAT = 10
MIN_POINTS = 20
#: Half-angle of the contact cone for the antipodal test. Upstream's GPG
#: sampler uses friction_coef 0.4 (21.8 deg); 30 deg leaves room for depth-camera
#: normal noise on a 10-18 mm cylinder (not tuned).
FRICTION_CONE_DEG = 30.0


class Grasp(TypedDict):
    position: list[float]
    approach: list[float]
    closing_axis: list[float]
    rotation: list[list[float]]
    width: float
    close_heading_deg: float
    tilt_deg: float
    n_points: int
    geometry_score: float
    network_score: float | None
    score: float


class ProposeResult(TypedDict):
    grasps: list[Grasp]
    n_sampled: int
    n_collision_free: int
    n_valid: int
    scorer: str


# ---------------------------------------------------------------------------
# Geometry (pure numpy)
# ---------------------------------------------------------------------------


def hand_frame(approach: np.ndarray, closing: np.ndarray) -> np.ndarray:
    """Rows: approach (x), closing axis (y), minor axis (z), as upstream's ``grasp_matrix``."""
    a = np.asarray(approach, float)
    a = a / np.linalg.norm(a)
    c = np.asarray(closing, float)
    c = c - a * float(a @ c)
    c = c / np.linalg.norm(c)
    return np.stack([a, c, np.cross(a, c)])


def to_hand(points: np.ndarray, centre: np.ndarray, frame: np.ndarray) -> np.ndarray:
    """Points in the hand frame whose origin is the middle of the fingertip line."""
    return (np.asarray(points, float) - np.asarray(centre, float)) @ frame.T


def regions(local: np.ndarray, gripper: dict[str, float]) -> dict[str, np.ndarray]:
    """Masks of the closing region and the finger / palm boxes.

    The origin is the fingertip line's middle; the fingers run from x = 0
    (tips) back to x = -finger_length, the palm behind them.
    """
    w = gripper["max_opening"] / 2
    t = gripper["finger_thickness"]
    L = gripper["finger_length"]
    fz = gripper["finger_width"] / 2
    x, y, z = local[:, 0], local[:, 1], local[:, 2]
    in_x = (x <= 0) & (x >= -L)
    in_z = np.abs(z) <= fz
    closing = in_x & in_z & (np.abs(y) < w)
    fingers = in_x & in_z & (np.abs(y) >= w) & (np.abs(y) <= w + t)
    palm = (x < -L) & (x >= -L - gripper["palm_depth"]) & in_z & (np.abs(y) <= w + t)
    return {"closing": closing, "fingers": fingers, "palm": palm}


def fingertips_z(centre: np.ndarray, frame: np.ndarray, gripper: dict[str, float]) -> float:
    """Lowest world z of the two fingertip corners (the table check)."""
    w = gripper["max_opening"] / 2 + gripper["finger_thickness"]
    fz = gripper["finger_width"] / 2
    corners = [centre + sy * w * frame[1] + sz * fz * frame[2] for sy in (-1, 1) for sz in (-1, 1)]
    return float(min(c[2] for c in corners))


def estimate_normals(points: np.ndarray, k: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Per-point normal and principal (largest variance) axis from the k nearest neighbours."""
    from scipy.spatial import cKDTree

    pts = np.asarray(points, float)
    k = min(k, len(pts))
    _, idx = cKDTree(pts).query(pts, k=k)
    nb = pts[idx] - pts[idx].mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb)
    _, vecs = np.linalg.eigh(cov)
    normals = vecs[:, :, 0]
    major = vecs[:, :, 2]
    up = normals[:, 2] < 0
    normals[up] *= -1
    return normals, major


def geometry_score(local_closing: np.ndarray, gripper: dict[str, float]) -> float:
    """Centred, well-filled closing region: 1 when the object sits mid-jaw and fills the pad depth."""
    if len(local_closing) == 0:
        return 0.0
    w = gripper["max_opening"] / 2
    y_mid = 0.5 * (local_closing[:, 1].max() + local_closing[:, 1].min())
    centred = 1.0 - min(1.0, abs(y_mid) / w)
    depth = min(
        1.0, (local_closing[:, 0].max() - local_closing[:, 0].min()) / gripper["finger_length"]
    )
    fill = min(1.0, len(local_closing) / (4 * MIN_POINTS))
    return float(centred * (0.5 + 0.5 * depth) * fill)


def check_grasp(
    points: np.ndarray,
    centre: np.ndarray,
    frame: np.ndarray,
    gripper: dict[str, Any] | None = None,
    table_z: float | None = None,
    min_points: int = MIN_POINTS,
    table_clearance: float = 0.002,
    normals: np.ndarray | None = None,
    friction_cone_deg: float = FRICTION_CONE_DEG,
) -> dict[str, Any]:
    """Whether one hand pose is a valid grasp of ``points`` for ``gripper``.

    Valid: no point in a finger or the palm, the fingertips at least
    ``table_clearance`` over ``table_z``, at least ``min_points`` points in
    the closing region, their span along the closing axis inside the
    opening less 2 mm, and antipodal contacts: the median normal of the points
    within 2 mm of each jaw side is within ``friction_cone_deg`` of the
    closing axis (``normals`` per point; estimated when not given). The same
    test grades every proposer in the comparison.
    """
    g = _gripper(gripper)
    local = to_hand(points, centre, frame)
    r = regions(local, g)
    inside = local[r["closing"]]
    span = float(np.ptp(inside[:, 1])) if len(inside) else 0.0
    antipodal = 0.0
    if len(inside) >= min_points:
        if normals is None:
            normals = estimate_normals(points)[0]
        n_in = np.abs(np.asarray(normals)[r["closing"]] @ frame[1])
        y = inside[:, 1]
        sides = [n_in[y <= y.min() + 0.002], n_in[y >= y.max() - 0.002]]
        antipodal = float(min(np.median(sd) for sd in sides))
    reasons = []
    if r["fingers"].any() or r["palm"].any():
        reasons.append("collision")
    if table_z is not None and fingertips_z(centre, frame, g) < table_z + table_clearance:
        reasons.append("table")
    if len(inside) < min_points:
        reasons.append("few_points")
    if span > g["max_opening"] - 0.002:
        reasons.append("too_wide")
    if len(inside) >= min_points and antipodal < math.cos(math.radians(friction_cone_deg)):
        reasons.append("not_antipodal")
    return {
        "valid": not reasons,
        "reasons": reasons,
        "n_points": int(len(inside)),
        "span": span,
        "antipodal": antipodal,
        "local": inside,
    }


def _heading_deg(closing: np.ndarray) -> float:
    return float(math.degrees(math.atan2(closing[1], closing[0])) % 180.0)


def sample_candidates(
    points: np.ndarray,
    gripper: dict[str, float],
    n_samples: int,
    max_tilt_deg: float,
    table_z: float | None,
    rng: np.random.Generator,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """GPG candidates ``(centre, frame)`` that are collision free, best-effort ``n_samples`` seeds."""
    normals, major = estimate_normals(points)
    out = []
    seeds = rng.choice(len(points), size=min(n_samples, len(points)), replace=False)
    down = np.array([0.0, 0.0, -1.0])
    w = gripper["max_opening"] / 2
    for i in seeds:
        p, n, m = points[i], normals[i], major[i]
        # The jaws close across the surface (upstream: binormal = normal) or, for a
        # thin body whose normal points up, across its principal axis.
        for closing in (n, np.cross(m, down)):
            if np.linalg.norm(closing) < 1e-6:
                continue
            closing = closing / np.linalg.norm(closing)
            # Approaches: rotate straight-down about the closing axis.
            a0 = down - closing * float(down @ closing)
            if np.linalg.norm(a0) < 0.3:
                continue
            a0 = a0 / np.linalg.norm(a0)
            for tilt in np.radians(np.linspace(-max_tilt_deg, max_tilt_deg, 5)):
                approach = a0 * math.cos(tilt) + np.cross(closing, a0) * math.sin(tilt)
                frame = hand_frame(approach, closing)
                # Put the point mid-jaw, the tips just past it, then back off along
                # the approach until nothing is in a finger or the palm.
                centre = p + frame[0] * (gripper["finger_length"] / 2)
                for _ in range(16):
                    local = to_hand(points, centre, frame)
                    r = regions(local, gripper)
                    low = (
                        table_z is not None
                        and fingertips_z(centre, frame, gripper) < table_z + 0.0025
                    )
                    if not (r["fingers"].any() or r["palm"].any() or low):
                        break
                    centre = centre - frame[0] * 0.003
                else:
                    continue
                inside = local[r["closing"]]
                if len(inside):
                    mid = 0.5 * (inside[:, 1].max() + inside[:, 1].min())
                    if abs(mid) < w:
                        centre = centre + frame[1] * mid
                out.append((centre, frame))
    return out


def _dedupe(cands: list[tuple[np.ndarray, np.ndarray]], tol: float = 0.003) -> list:
    kept: list[tuple[np.ndarray, np.ndarray]] = []
    for c, f in cands:
        if all(np.linalg.norm(c - k) > tol or abs(float(f[1] @ kf[1])) < 0.97 for k, kf in kept):
            kept.append((c, f))
    return kept


# ---------------------------------------------------------------------------
# Network (lazy torch)
# ---------------------------------------------------------------------------

_lock = threading.Lock()
_model = None
_classes = None


def _network():
    global _classes
    if _classes is not None:
        return _classes
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class STN3d(nn.Module):
        def __init__(self, num_points=2500, input_chann=3):
            super().__init__()
            self.num_points = num_points
            self.conv1 = torch.nn.Conv1d(input_chann, 64, 1)
            self.conv2 = torch.nn.Conv1d(64, 128, 1)
            self.conv3 = torch.nn.Conv1d(128, 1024, 1)
            self.mp1 = torch.nn.MaxPool1d(num_points)
            self.fc1 = nn.Linear(1024, 512)
            self.fc2 = nn.Linear(512, 256)
            self.fc3 = nn.Linear(256, 9)
            self.relu = nn.ReLU()
            self.bn1 = nn.BatchNorm1d(64)
            self.bn2 = nn.BatchNorm1d(128)
            self.bn3 = nn.BatchNorm1d(1024)
            self.bn4 = nn.BatchNorm1d(512)
            self.bn5 = nn.BatchNorm1d(256)

        def forward(self, x):
            batchsize = x.size()[0]
            x = F.relu(self.bn1(self.conv1(x)))
            x = F.relu(self.bn2(self.conv2(x)))
            x = F.relu(self.bn3(self.conv3(x)))
            x = self.mp1(x)
            x = x.view(-1, 1024)
            x = F.relu(self.bn4(self.fc1(x)))
            x = F.relu(self.bn5(self.fc2(x)))
            x = self.fc3(x)
            iden = torch.eye(3, dtype=x.dtype, device=x.device).view(1, 9).repeat(batchsize, 1)
            return (x + iden).view(-1, 3, 3)

    class PointNetfeat(nn.Module):
        def __init__(self, num_points=2500, input_chann=3, global_feat=True):
            super().__init__()
            self.stn = STN3d(num_points=num_points, input_chann=input_chann)
            self.conv1 = torch.nn.Conv1d(input_chann, 64, 1)
            self.conv2 = torch.nn.Conv1d(64, 128, 1)
            self.conv3 = torch.nn.Conv1d(128, 1024, 1)
            self.bn1 = nn.BatchNorm1d(64)
            self.bn2 = nn.BatchNorm1d(128)
            self.bn3 = nn.BatchNorm1d(1024)
            self.mp1 = torch.nn.MaxPool1d(num_points)
            self.num_points = num_points
            self.global_feat = global_feat

        def forward(self, x):
            trans = self.stn(x)
            x = torch.bmm(x.transpose(2, 1), trans).transpose(2, 1)
            x = F.relu(self.bn1(self.conv1(x)))
            x = F.relu(self.bn2(self.conv2(x)))
            x = self.bn3(self.conv3(x))
            x = self.mp1(x).view(-1, 1024)
            return x, trans

    class PointNetCls(nn.Module):
        def __init__(self, num_points=2500, input_chann=3, k=2):
            super().__init__()
            self.num_points = num_points
            self.feat = PointNetfeat(num_points, input_chann=input_chann, global_feat=True)
            self.fc1 = nn.Linear(1024, 512)
            self.fc2 = nn.Linear(512, 256)
            self.fc3 = nn.Linear(256, k)
            self.bn1 = nn.BatchNorm1d(512)
            self.bn2 = nn.BatchNorm1d(256)
            self.relu = nn.ReLU()

        def forward(self, x):
            x, trans = self.feat(x)
            x = F.relu(self.bn1(self.fc1(x)))
            x = F.relu(self.bn2(self.fc2(x)))
            return F.log_softmax(self.fc3(x), dim=-1), trans

    _classes = {"STN3d": STN3d, "PointNetfeat": PointNetfeat, "PointNetCls": PointNetCls}
    return _classes


class _Unpickler(pickle.Unpickler):
    """Upstream saved the whole module (``torch.save(model)``); map its classes onto the copies above."""

    def find_class(self, module, name):
        if module in ("model.pointnet", "pointnet", "PointNetGPD.model.pointnet"):
            classes = _network()
            if name in classes:
                return classes[name]
            raise pickle.UnpicklingError(f"unexpected class {module}.{name} in the checkpoint")
        return super().find_class(module, name)


class _PickleModule:
    Unpickler = _Unpickler
    load = pickle.load


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint_file() -> str:
    override = os.environ.get("GAP_POINTNETGPD_CHECKPOINT_PATH")
    if override:
        return override
    root = (
        os.environ.get("GAP_POINTNETGPD_CACHE")
        or Path.home() / ".cache" / "roboskillhub" / "pointnetgpd"
    )
    dest = Path(root) / "pointnetgpd_3class.model"
    if dest.is_file() and _sha256(dest) == CHECKPOINT_SHA256:
        return str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part")
    logger.info("[pointnetgpd] downloading %s", CHECKPOINT_URL)
    urllib.request.urlretrieve(CHECKPOINT_URL, part)
    got = _sha256(part)
    if got != CHECKPOINT_SHA256:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"{CHECKPOINT_URL} has sha256 {got}, expected {CHECKPOINT_SHA256}")
    part.replace(dest)
    return str(dest)


def weights_cached() -> bool | None:
    """Filesystem-only probe for ``gap check``."""
    if os.environ.get("GAP_POINTNETGPD_CHECKPOINT_PATH"):
        return True
    root = (
        os.environ.get("GAP_POINTNETGPD_CACHE")
        or Path.home() / ".cache" / "roboskillhub" / "pointnetgpd"
    )
    return (Path(root) / "pointnetgpd_3class.model").is_file()


def prefetch() -> None:
    """Download the pinned checkpoint (6.5 MB)."""
    _checkpoint_file()


def _get_model():
    global _model
    with _lock:
        if _model is None:
            import torch

            model = torch.load(
                _checkpoint_file(),
                map_location="cpu",
                weights_only=False,
                pickle_module=_PickleModule,
            )
            if isinstance(model, torch.nn.DataParallel):
                model = model.module
            model = model.to(os.environ.get("GAP_POINTNETGPD_DEVICE", "cpu")).eval()
            _model = model
        return _model


def network_scores(locals_: list[np.ndarray], seed: int = 0) -> list[float]:
    """Mean class-2 ("good") probability over the majority votes, per closing-region cloud."""
    import torch

    model = _get_model()
    device = next(model.parameters()).device
    rng = np.random.default_rng(seed)
    out = []
    with torch.no_grad():
        for pts in locals_:
            if len(pts) < MIN_POINTS:
                out.append(0.0)
                continue
            batch = np.stack(
                [
                    pts[rng.choice(len(pts), NUM_POINTS, replace=len(pts) < NUM_POINTS)]
                    for _ in range(REPEAT)
                ]
            )
            x = torch.as_tensor(batch.transpose(0, 2, 1), dtype=torch.float32, device=device)
            prob = model(x)[0].exp().cpu().numpy()
            pred = prob.argmax(1)
            vote = np.bincount(pred, minlength=3).argmax()
            out.append(float(prob[pred == vote, 2].mean()))
    return out


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def _gripper(gripper: dict[str, Any] | None) -> dict[str, float]:
    """The hand's geometry [m]: ``max_opening`` (or robot.describe_gripper's ``span_m`` /
    ``max_open_width_m``), ``finger_length`` and ``palm_depth`` required; raises naming
    the missing ones."""
    given = dict(gripper or {})
    g = dict(FINGER_DEFAULTS)
    for alias in ("max_open_width_m", "span_m"):
        if given.get(alias) is not None and given.get("max_opening") is None:
            given["max_opening"] = given[alias]
    for k in (*FINGER_DEFAULTS, *REQUIRED_GRIPPER):
        if given.get(k) is not None:
            g[k] = float(given[k])
    missing = [k for k in REQUIRED_GRIPPER if k not in g]
    if missing:
        raise ToolError(
            f"pointnetgpd: gripper must state {', '.join(missing)} [m] (the robot's hand: "
            "robot.describe_gripper's span_m for max_opening; no default)"
        )
    return g


@tool(
    name="pointnetgpd.propose",
    summary="Ranked 6-DoF parallel-jaw grasps on a segmented world point cloud, scored from the points between the fingers.",
    tags=("perception", "grasping"),
)
def propose(
    points: np.ndarray,
    table_z: float | None = None,
    gripper: dict[str, Any] | None = None,
    n: int = 10,
    n_samples: int = 120,
    max_tilt_deg: float = 30.0,
    score: str = "network",
    seed: int = 0,
) -> ProposeResult:
    """Ranked 6-DoF parallel-jaw grasps on one object's world point cloud.

    Args:
        points: ``[N, 3]`` world points of the target (segmented: a mask's
            depth back-projected, table removed), metres.
        table_z: Support height; fingertips must stay 2 mm over it.
        gripper: Hand geometry [m], required: ``max_opening`` (or
            ``robot.describe_gripper``'s ``span_m`` / ``max_open_width_m``),
            ``finger_length``, ``palm_depth``; optional ``finger_width``,
            ``finger_thickness``. Missing fields raise, naming them.
        n: Most grasps returned.
        n_samples: Surface points seeded.
        max_tilt_deg: Largest approach tilt from straight down.
        score: ``"network"`` (PointNetGPD's 3-class model, then geometry as
            tie-break) or ``"geometry"`` (no torch).
        seed: Sampling seed.
    """
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < MIN_POINTS:
        raise ToolError(f"pointnetgpd.propose needs >= {MIN_POINTS} points, got {len(pts)}")
    if score not in ("network", "geometry"):
        raise ToolError(f"score must be 'network' or 'geometry', got {score!r}")
    g = _gripper(gripper)
    rng = np.random.default_rng(seed)
    cands = _dedupe(sample_candidates(pts, g, n_samples, max_tilt_deg, table_z, rng))
    normals = estimate_normals(pts)[0]
    checked = [(c, f, check_grasp(pts, c, f, g, table_z, normals=normals)) for c, f in cands]
    valid = [(c, f, chk) for c, f, chk in checked if chk["valid"]]
    geo = [geometry_score(chk["local"], g) * chk["antipodal"] for _, _, chk in valid]
    net: list[float | None] = [None] * len(valid)
    if score == "network" and valid:
        net = list(network_scores([chk["local"] for _, _, chk in valid], seed=seed))
    grasps: list[Grasp] = []
    for (c, f, chk), gs, ns in zip(valid, geo, net, strict=True):
        total = gs if ns is None else ns + 0.1 * gs
        grasps.append(
            Grasp(
                position=[float(v) for v in c],
                approach=[float(v) for v in f[0]],
                closing_axis=[float(v) for v in f[1]],
                rotation=f.T.tolist(),
                width=float(min(g["max_opening"], chk["span"] + 0.01)),
                close_heading_deg=_heading_deg(f[1]),
                tilt_deg=float(math.degrees(math.acos(max(-1.0, min(1.0, -f[0][2]))))),
                n_points=chk["n_points"],
                geometry_score=gs,
                network_score=ns,
                score=float(total),
            )
        )
    grasps.sort(key=lambda gr: -gr["score"])
    return ProposeResult(
        grasps=grasps[:n],
        n_sampled=len(cands),
        n_collision_free=sum(1 for *_, chk in checked if "collision" not in chk["reasons"]),
        n_valid=len(valid),
        scorer=score,
    )


@tool(
    name="pointnetgpd.check",
    summary="Whether one hand pose is a valid grasp of a point cloud for the gripper, with the reasons.",
    tags=("perception", "grasping"),
)
def check(
    points: np.ndarray,
    position: list[float],
    approach: list[float],
    closing_axis: list[float],
    table_z: float | None = None,
    gripper: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Whether one hand pose (fingertip-line centre, approach, closing axis) is a valid grasp of ``points``."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    chk = check_grasp(
        pts,
        np.asarray(position, float),
        hand_frame(approach, closing_axis),
        _gripper(gripper),
        table_z,
    )
    return {
        "valid": chk["valid"],
        "reasons": chk["reasons"],
        "n_points": chk["n_points"],
        "span": chk["span"],
        "antipodal": chk["antipodal"],
    }
