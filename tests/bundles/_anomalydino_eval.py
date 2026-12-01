"""verifying-assembly-state-anomalydino against detecting-disturbed-pieces-by-snapshot-diff on the
synthetic boards of _snapshot_scenes (jigsaw, LEGO bricks on a plate, standing dominoes; overhead
and wrist cameras). Not collected by pytest; needs a GPU (DINOv2) and transformers:

    python tests/bundles/_anomalydino_eval.py --trials 8 --first-seed 2000 --out out/anomalydino.json

Per trial: 3 reference renders of the good board (each with its own lighting drift and camera bump),
then current frames with a fresh nuisance: no change, one item shifted 2 / 5 / 10 mm, turned 10 deg,
removed, (dominoes) toppled, an object added. AnomalyDINO gets all 3 references (threshold from
their leave-one-out scores); snapshot-diff gets the first reference and the item masks. A frame is
"flagged" when AnomalyDINO says anomalous / snapshot-diff says anything but unchanged.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import types
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
if "gap" not in sys.modules:  # run without the hub env: the scripts only need the type name
    try:
        import gap  # noqa: F401
    except ImportError:
        sys.modules["gap"] = types.SimpleNamespace(NodeContext=object)
import _snapshot_diff_eval as E  # noqa: E402
import _snapshot_scenes as S  # noqa: E402


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _dinov2():
    try:
        import gap_core  # noqa: F401
    except ImportError:
        errs = types.ModuleType("gap_core.errors")
        errs.ToolError = type("ToolError", (Exception,), {})
        errs.PerceptionFailed = type("PerceptionFailed", (Exception,), {})
        tl = types.ModuleType("gap_core.tools")
        tl.tool = lambda **kw: (lambda f: f)
        sys.modules.update({"gap_core": types.ModuleType("gap_core"), "gap_core.errors": errs,
                            "gap_core.tools": tl})  # fmt: skip
    return _load(ROOT / "tools/dinov2/tools.py", "dinov2_tools")


class Ctx:
    def __init__(self, dino):
        self.dino = dino

    def tool(self, name, **kw):
        assert name == "dinov2.embed_patches", name
        return self.dino.embed_patches(**kw)


def trial(kind, cam, seed, ad, diff, ctx):
    rng = np.random.default_rng(seed)
    sc = S.build(kind, seed, cam)
    t_cam, k = S.camera_pose(cam)
    refs = []
    for _ in range(3):
        lg, t = E._nuisance(rng, t_cam)
        r, ids = S.render(sc, t, k, lighting=lg, seed=int(rng.integers(1 << 30)))
        r["pose"] = S.se3(t_cam)
        refs.append(r)
    ids = S.render(sc, t_cam, k, seed=seed)[1]
    items = [{"id": i, "mask": m} for i, m in S.item_masks(sc, ids).items() if m.sum() >= 4]
    target = items[int(rng.integers(len(items)))]["id"]
    rows = []

    def check(label, scene, value=None):
        lg, t = E._nuisance(rng, t_cam)
        cur, _ = S.render(scene, t, k, lighting=lg, seed=int(rng.integers(1 << 30)))
        cur["pose"] = S.se3(t_cam if cam == "overhead" else S.bump(t, rng, 0.15, 0.001))
        a = ad.run(ctx, [r["rgb"] for r in refs], observation=cur)
        d = diff.run(E._Ctx(), refs[0], items, current=cur, region=E.REGION)
        rows.append({"kind": kind, "cam": cam, "label": label, "value": value,
                     "ad_score": a["score"], "ad_thr": a["threshold"], "ad_flag": a["route"] == "anomalous",
                     "diff_route": d["route"], "diff_flag": d["route"] != "unchanged"})  # fmt: skip

    check("none", sc)
    for mm in (2, 5, 10):
        ang = rng.uniform(0, 2 * math.pi)
        check("shift", S.shift(sc, target, mm / 1000 * math.cos(ang), mm / 1000 * math.sin(ang)), mm)
    check("turn", S.shift(sc, target, 0, 0, 10.0), 10)
    if kind == "domino":
        check("topple", S.topple(sc, target, float(rng.uniform(0, 360))))
    check("remove", S.remove(sc, target))
    for _ in range(200):
        xy = rng.uniform(-0.09, 0.09, 2)
        if all(np.abs(xy - b.center[:2]).max() > b.half[:2].max() + 0.0195 for b in sc.items()):
            break
    check("add_object", S.add_object(sc, (float(xy[0]), float(xy[1]))))
    return rows


def auroc(neg, pos):
    if not neg or not pos:
        return float("nan")
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def summarize(rows):
    g = defaultdict(list)
    for r in rows:
        g[(r["kind"], r["cam"])].append(r)
    lines = []
    for key, rs in sorted(g.items()):
        none = [r for r in rs if r["label"] == "none"]
        lines.append(f"## {key[0]} / {key[1]}  (no-change frames {len(none)})")
        lines.append(f"  false alarms: anomalydino {sum(r['ad_flag'] for r in none)}, snapshot-diff {sum(r['diff_flag'] for r in none)}")
        cases = sorted({(r["label"], r["value"]) for r in rs if r["label"] != "none"}, key=str)
        for lab, v in cases:
            sel = [r for r in rs if r["label"] == lab and r["value"] == v]
            lines.append(
                f"  {lab}{'' if v is None else ' ' + str(v)}: anomalydino {sum(r['ad_flag'] for r in sel)}/{len(sel)}"
                f" (AUROC vs no-change {auroc([r['ad_score'] for r in none], [r['ad_score'] for r in sel]):.2f}),"
                f" snapshot-diff {sum(r['diff_flag'] for r in sel)}/{len(sel)}"
            )
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--first-seed", type=int, default=2000)
    ap.add_argument("--out", default="anomalydino_eval.json")
    a = ap.parse_args()
    ad = _load(ROOT / "skills/verifying-assembly-state-anomalydino/scripts/score_anomaly.py", "score_anomaly")
    diff = E._skill()
    ctx = Ctx(_dinov2())
    rows = []
    for kind in ("jigsaw", "lego", "domino"):
        for cam in ("overhead", "wrist"):
            for s in range(a.trials):
                rows += trial(kind, cam, a.first_seed + s, ad, diff, ctx)
            print(kind, cam, "done", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, default=float))
    text = summarize(rows)
    print(text)
    Path(a.out).with_suffix(".txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
