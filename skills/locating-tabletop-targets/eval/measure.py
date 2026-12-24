# SPDX-License-Identifier: Apache-2.0
"""Score locate_target.py on the starts saved by render_twins.py, against the simulator's truth.

    python measure.py FRAMES --split holdout --depth clean white station --out rows.json

    python measure.py FRAMES --placed --split holdout --depth clean station

The appearance of each target comes from ``train/0``, the captured start, through
``derive_appearance.py`` with clean depth. ``--looks 5`` adds the first four ``table`` states of
``train``, which show it turned over and in other light. ``--placed`` scores the states of
``render_twins.py --state``: is the target in its container, and does the locator say so? ``white`` is the core's own per-pixel noise at 2 mm, the
top of its range. ``station`` is a depth model of the real station (``gap_eval/station_depth.py``, not in this repository): the overhead camera's grain and
stereo holes, with ``overhead_plane`` rebuilt from that one camera, as the real station serves it.
"""

import argparse
import importlib.util
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import derive_appearance  # noqa: E402
import locate_target as see  # noqa: E402

# (body, kind), and for a few the scene whose reference frames describe it. Those lie in a container
# here and on the table there, as after a placement.
TARGETS = {
    "apple": [
        ("red_apple", "object"),
        ("ceramic_bowl", "container"),
        ("banana", "object", "banana-in"),
    ],
    "apple-2": [("red_apple", "object"), ("ceramic_bowl", "container")],
    "banana-in": [("banana", "object"), ("ceramic_bowl", "container")],
    "banana-out": [("banana", "object"), ("red_apple", "object"), ("ceramic_bowl", "container")],
    "pen": [
        ("dark_marker", "object"),
        ("banana", "object"),
        ("ceramic_bowl", "container"),
        ("red_apple", "object", "apple"),
    ],
    "ring": [("orange_ring", "object"), ("blue_marker", "object"), ("red_box", "container")],
}
STATES = ("start", "table", "beside", "rim", "inside", "empty", "other", "end")
LONG = {"banana", "blue_marker", "red_box"}


def observation(file, depth, seed):
    """The saved frames as get_observation returns them, with the chosen depth error."""
    frames = {}
    for name in ("top", "overhead_plane"):
        frames[name] = {
            "name": name,
            "rgb": file[f"{name}.rgb"],
            "depth": file[f"{name}.depth"],
            "intrinsics": file[f"{name}.intrinsics"].tolist(),
            "pose": json.loads(str(file[f"{name}.pose"])),
        }
    if depth == "white":
        rng = np.random.default_rng(seed)
        for frame in frames.values():
            frame["depth"] = frame["depth"] + rng.normal(0, 0.002, frame["depth"].shape)
    if depth == "station":
        spec = importlib.util.find_spec("gap_eval") or importlib.util.find_spec("station_depth")
        if spec is None:
            raise SystemExit(
                "station depth needs LAB (for gap_eval/station_depth.py) on PYTHONPATH"
            )
        from gap_eval import station_depth

        lens, rgb = file["native.intrinsics"], file["native.rgb"]
        native = station_depth.measured(file["native.depth"], lens[0][0], seed, 0)
        size = {n: f["rgb"].shape[1::-1] for n, f in frames.items()}
        top, above = frames["top"], frames["overhead_plane"]
        top["rgb"], top["depth"] = station_depth.resampled(rgb, native, size["top"])
        above["rgb"], above["depth"] = station_depth.reprojected(
            rgb,
            native,
            lens,
            file["top.transform"],
            above["intrinsics"],
            file["overhead_plane.transform"],
            size["overhead_plane"],
        )
    return {"cameras": list(frames.values())}


def truth(points):
    """The same box, from points all over the real surface."""
    yaw, centre, half = see._outline(points[:, :2])
    return {
        "yaw": yaw,
        "centre": centre,
        "half": half,
        "top": points[:, 2].max(),
        "low": points[:, 2].min(),
    }


def score(job):
    path, scene, body, kind, want, depth = job
    file = np.load(path)
    seed = int(file["seed"]) % 2**31
    out = see.locate(observation(file, depth, seed), want)
    real = truth(file[f"truth.{body}"])
    row = {"scene": scene, "body": body, "kind": kind, "depth": depth, "instance": path.stem}
    row.update(route=out["route"], score=round(out["score"], 3), reason=out["reason"])
    row["hidden"] = round(out["hidden_fraction"], 3)
    if out["target_obb"]:
        box = out["target_obb"]
        centre = np.array([box["center"]["x"], box["center"]["y"]])
        yaw = 2 * math.atan2(box["orientation"]["z"], box["orientation"]["w"])
        quarter = math.pi / 2 if kind == "container" else math.pi
        turn = (yaw - real["yaw"] + quarter / 2) % quarter - quarter / 2
        row["error_xy"] = (1000 * (centre - real["centre"])).round(2).tolist()
        row["xy_mm"] = round(1000 * float(np.hypot(*(centre - real["centre"]))), 2)
        row["yaw_deg"] = round(math.degrees(abs(turn)), 2) if body in LONG else None
        row["top_mm"] = round(1000 * float(out["top_z"] - real["top"]), 2)
        row["half_mm"] = (
            (1000 * (np.array([box["extent"]["x"], box["extent"]["y"]]) - real["half"]))
            .round(2)
            .tolist()
        )
        row["low_mm"] = round(
            1000 * float(box["center"]["z"] - box["extent"]["z"] - real["low"]), 2
        )
        # The answer is about another thing when its centre lies outside the real one's box.
        row["wrong"] = bool(row["xy_mm"] > 1000 * float(real["half"][0]))
    return row


def placed(job):
    """One look at the target with its container described too, against where it truly is."""
    path, scene, body, state, want, container, depth = job
    file = np.load(path)
    out = see.locate(observation(file, depth, int(file["seed"]) % 2**31), want, None, container)
    real, bowl = truth(file[f"truth.{body}"]), truth(file["truth." + container["name"]])
    told = json.loads(str(file["state"])) if "state" in file.files else {}
    where = told.get("where") or (
        "in" if np.hypot(*(real["centre"] - bowl["centre"])) < bowl["half"][1] else "out"
    )
    if where == "in" and "table" in told.get("touching", ()):
        where = "out"
    if where == "in" and file[f"truth.{body}"][:, 2].mean() > bowl["top"]:
        where = "rim"  # over the opening, but the task's own test wants its middle below the rim
    if real["top"] < -0.05:
        where = "gone"  # it rolled off the table
    row = {"scene": scene, "state": state, "depth": depth, "instance": path.stem, "where": where}
    row.update(
        route=out["route"], place=out["place"], reason=out["reason"], score=round(out["score"], 3)
    )
    inside = out["route"] == "located" and out["place"] == "in"
    if out["target_obb"] and where != "gone":
        centre = np.array([out["target_obb"]["center"][a] for a in "xy"])
        row["xy_mm"] = round(1000 * float(np.hypot(*(centre - real["centre"]))), 1)
        below = float(bowl["top"] - file[f"truth.{body}"][:, 2].mean())
        lift = out["target_obb"]["center"]["z"] - (real["top"] + real["low"]) / 2
        row["z_mm"] = round(1000 * float(lift), 1)
        row["below_mm"] = [round(1000 * v, 1) for v in (out["below_rim"], below)]
    mine = row.get("xy_mm", 1e9) < 1000 * float(real["half"][0])
    if out["route"] != "located":
        row["verdict"] = "right" if where == "gone" else "missed"
    elif inside and where != "in":
        row["verdict"] = "false in"
    elif where == "gone" or not mine or inside != (where == "in"):
        row["verdict"] = "wrong"
    else:
        row["verdict"] = "right"
    return row


def placed_table(rows):
    names = ("right", "missed", "wrong", "false in")
    lines = [
        "| target | truly | depth | trials | " + " | ".join(names) + " | XY mm, median / 95% |",
        "| --- " * 9 + "|",
    ]
    for key in sorted({(r["scene"], r["where"], r["depth"]) for r in rows}):
        mine = [r for r in rows if (r["scene"], r["where"], r["depth"]) == key]
        off = [r["xy_mm"] for r in mine if r["verdict"] == "right" and "xy_mm" in r]
        two = "{:.1f} / {:.1f}".format(*np.percentile(off, [50, 95])) if off else ""
        counts = " | ".join(str(sum(r["verdict"] == n for r in mine)) for n in names)
        lines.append(f"| {' | '.join(key)} | {len(mine)} | {counts} | {two} |")
    return "\n".join(lines)


def table(rows):
    lines = [
        "| target | depth | located | ambiguous | not found | wrong object | XY mm, median / 95% | heading deg | top mm |"
    ]
    lines.append("| --- " * 9 + "|")
    keys = sorted({(r["scene"], r["body"], r["depth"]) for r in rows})
    for key in keys:
        mine = [r for r in rows if (r["scene"], r["body"], r["depth"]) == key]
        good = [r for r in mine if r["route"] == "located" and not r["wrong"]]
        count = {
            k: sum(r["route"] == k for r in mine) for k in ("located", "ambiguous", "not_found")
        }

        def two(name, good=good):
            have = [abs(r[name]) for r in good if r.get(name) is not None]
            return "{:.1f} / {:.1f}".format(*np.percentile(have, [50, 95])) if have else ""

        wrong = sum(bool(r.get("wrong")) and r["route"] == "located" for r in mine)
        lines.append(
            f"| {key[0]} {key[1]} | {key[2]} | {count['located']}/{len(mine)} | {count['ambiguous']} "
            f"| {count['not_found']} | {wrong} | {two('xy_mm')} | {two('yaw_deg')} | {two('top_mm')} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("frames", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--depth", nargs="+", default=["clean", "white", "station"])
    parser.add_argument("--scenes", nargs="+", default=list(TARGETS))
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--placed", action="store_true")
    parser.add_argument("--looks", type=int, default=1)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    def appearance(scene, body, kind, *source, looks=args.looks):
        folder = args.frames / (source or [scene])[0]
        files = [folder / "train-0.npz", *sorted(folder.glob("table-train-*.npz"))]
        files = [np.load(f) for f in (files if looks > 1 else files[:1])]
        # A round one may have rolled off the table.
        files = [f for f in files if f[f"truth.{body}"][:, 2].max() > 0][:looks]
        views = [(observation(f, "clean", 0), truth(f[f"truth.{body}"])["centre"]) for f in files]
        want = derive_appearance.derive(*views[0], name=body, kind=kind, more=views[1:])
        print(scene, json.dumps(want), flush=True)
        return want

    jobs = []
    for scene in args.scenes:
        if args.placed:
            container = next(t[0] for t in TARGETS[scene] if t[1] == "container")
            holder, body = appearance(scene, container, "container", looks=1), TARGETS[scene][0][0]
            want = appearance(scene, body, "object")
            for state in STATES:
                tag = "" if state == "start" else f"{state}-"
                for path in sorted((args.frames / scene).glob(f"{tag}{args.split}-*.npz")):
                    jobs += [
                        (path, scene, body, state, want, holder, depth) for depth in args.depth
                    ]
            continue
        for body, kind, *source in TARGETS[scene]:
            want = appearance(scene, body, kind, *source)
            for path in sorted((args.frames / scene).glob(f"{args.split}-*.npz")):
                jobs += [(path, scene, body, kind, want, depth) for depth in args.depth]
    with Pool(args.jobs) as pool:
        rows = pool.map(placed if args.placed else score, jobs, chunksize=4)
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1))
    print(placed_table(rows) if args.placed else table(rows))
