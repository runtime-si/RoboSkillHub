"""Valid-grasp rate on recorded real pen RGB-D frames: PointNetGPD vs the OBB short-axis proposer.

    python tools/pointnetgpd/eval_pens.py FRAME.npz ...   (rgb, depth_m, K, T_base_camera)

Not part of the bundle's runtime. Each frame: the pen is the most elongated
connected blob 4-30 mm over the table; every proposer's top-1 (and all its
proposals) are graded by ``check_grasp`` with the linear_4310 geometry.
"""

from __future__ import annotations

import json
import sys
import types

import numpy as np
from scipy import ndimage

if "gap_core" not in sys.modules:
    gc = types.ModuleType("gap_core")
    for sub, attrs in {
        "errors": {"ToolError": type("ToolError", (Exception,), {})},
        "tools": {"tool": lambda **kw: lambda f: f},
    }.items():
        m = types.ModuleType(f"gap_core.{sub}")
        m.__dict__.update(attrs)
        sys.modules[f"gap_core.{sub}"] = m
    sys.modules["gap_core"] = gc
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import tools as T  # noqa: E402

YAM = {"max_opening": 0.094, "finger_length": 0.074, "palm_depth": 0.081}
"""The YAM linear_4310 (i2rt blade fingers) these pens were captured with."""


def segment(d):
    D, K, Tbc = d["depth_m"], d["K"], d["T_base_camera"]
    v, u = np.mgrid[: D.shape[0], : D.shape[1]]
    z = D
    P = (
        np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], -1) @ Tbc[:3, :3].T
        + Tbc[:3, 3]
    )
    ok = (D > 0.12) & (D < 1.0)
    table = np.percentile(P[..., 2][ok], 30)
    band = ok & (P[..., 2] > table + 0.004) & (P[..., 2] < table + 0.03)
    lab, n = ndimage.label(ndimage.binary_opening(band, iterations=2))
    best, score = None, 0.0
    for i in range(1, n + 1):
        pts = P[lab == i]
        if len(pts) < 300:
            continue
        xy = pts[:, :2] - pts[:, :2].mean(0)
        ev, vec = np.linalg.eigh(np.cov(xy.T))
        length = np.ptp(xy @ vec[:, 1])
        width = np.ptp(xy @ vec[:, 0])
        if 0.05 < length < 0.2 and width < 0.035 and length / max(width, 1e-3) > score:
            best, score = (pts, vec[:, 1], length, width), length / max(width, 1e-3)
    return best, table


def short_axis(pts, axis, table, g):
    """proposing-short-axis-grasps on the cloud's box: top-down, jaws across the long axis, 3 stations."""
    c = pts.mean(0)
    top = pts[:, 2].max()
    close = np.array([-axis[1], axis[0], 0.0])
    frame = T.hand_frame([0, 0, -1], close)
    out = []
    length = np.ptp((pts[:, :2] - c[:2]) @ axis)
    for s in (0.0, -0.25, 0.25):
        p = c.copy()
        p[:2] += s * length * axis
        # Tips 10 mm under the top or 2 mm over the table, whichever is higher (the box's grasp depth).
        p[2] = max(top - 0.010, table + 0.002 + 0.0001)
        out.append((p, frame))
    return out


def main(files):
    g = {**T.FINGER_DEFAULTS, **YAM}
    rows = []
    for f in files:
        d = np.load(f)
        seg, table = segment(d)
        if seg is None:
            rows.append({"frame": f, "segmented": False})
            continue
        pts, axis, length, width = seg
        pts = pts[np.random.default_rng(0).choice(len(pts), min(len(pts), 1500), replace=False)]
        row = {
            "frame": f.split("runs/")[1],
            "segmented": True,
            "length": round(float(length), 3),
            "width": round(float(width), 3),
            "n": len(pts),
        }
        sa = [T.check_grasp(pts, p, fr, g, table) for p, fr in short_axis(pts, axis, table, g)]
        row["short_axis_top1"] = sa[0]["valid"]
        row["short_axis_all"] = [s["valid"] for s in sa]
        row["short_axis_reasons"] = sa[0]["reasons"]
        for mode in ("geometry", "network"):
            r = T.propose(pts, table_z=table, gripper=g, n=10, n_samples=60, score=mode, seed=0)
            row[f"pngpd_{mode}_n_valid"] = r["n_valid"]
            row[f"pngpd_{mode}_n_sampled"] = r["n_sampled"]
            row[f"pngpd_{mode}_top1"] = bool(r["grasps"])
            if r["grasps"]:
                top = r["grasps"][0]
                ang = np.degrees(np.arccos(abs(np.dot(top["closing_axis"][:2], axis))))
                row[f"pngpd_{mode}_top1_cross_deg"] = round(float(ang), 1)
                row[f"pngpd_{mode}_top1_net"] = top["network_score"]
        rows.append(row)
        print(json.dumps(row), flush=True)
    seg = [r for r in rows if r["segmented"]]
    n = len(seg)
    summary = {
        "frames": len(rows),
        "segmented": n,
        "short_axis_top1_valid": sum(r["short_axis_top1"] for r in seg),
        "short_axis_any_valid": sum(any(r["short_axis_all"]) for r in seg),
        "pngpd_geometry_top1_valid": sum(r["pngpd_geometry_top1"] for r in seg),
        "pngpd_network_top1_valid": sum(r["pngpd_network_top1"] for r in seg),
        "pngpd_valid_per_sampled": round(
            sum(r["pngpd_geometry_n_valid"] for r in seg)
            / max(1, sum(r["pngpd_geometry_n_sampled"] for r in seg)),
            3,
        ),
        "pngpd_network_top1_across_pen(>60deg)": sum(
            r.get("pngpd_network_top1_cross_deg", 0) > 60 for r in seg
        ),
        "short_axis_fail_reasons": sorted({x for r in seg for x in r["short_axis_reasons"]}),
    }
    print("SUMMARY", json.dumps(summary))


if __name__ == "__main__":
    main(sys.argv[1:])
