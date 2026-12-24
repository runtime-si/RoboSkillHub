# SPDX-License-Identifier: Apache-2.0
"""Write the appearance_json of one object from reference observations and a point on it in each.

    python derive_appearance.py --frames DIR/000 --at 0.155 -0.008 --name bowl --kind container
    python derive_appearance.py --frames A/000 --at -0.075 0.105 --frames B/000 --at 0.02 0.11 --name apple

One look shows one side in one light. An apple with a pale top and a dark red side needs both, so
give several looks of an object that can come to rest turned over.

For the author of a graph. The graph itself runs only ``locate_target.py``. ``--frames`` is the
common start of one ``.npz`` for each camera with rgb, depth, intrinsics and pose, as
``gap_eval --frames`` saves them. The colours grow outwards from the point until they stop
changing. ``--radius`` takes everything that stands within that distance instead, which suits an
isolated object of several colours.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import locate_target as see  # noqa: E402

SHARE = 0.05
"""A colour on less of the object than this is left to the locator, which adds stray specks itself."""

SPARE = 0.25
"""Foreign points a range may keep, as a share of the object's own [1]. Cutting off the last few would
make it too narrow for other light, and size and connection tell those apart."""

COMMON = 1.0
"""A colour found this many times as often elsewhere as on the object is left out if another will do."""

LEAK = 1.6
"""A piece that grows by more than this in one step has spread into its neighbour."""


def kinds(hsv):
    """Split points into runs of hue, dark ones and light ones. Yields (mask, name)."""
    hue, sat, val = hsv.T
    vivid = (sat > 0.25) & (val > 0.12)
    dark = ~vivid & (val < 0.35)
    bins = (hue / 10).astype(int) % 36
    used = np.bincount(bins[vivid], minlength=36) > 0.01 * len(hsv)
    if used.all():
        yield vivid, "vivid"
    elif used.any():
        # The circle of hues is cut where 10 degrees hold nothing.
        shift = int(np.flatnonzero(~used)[0])
        turned = np.roll(used, -shift)
        run = np.cumsum(np.diff(np.r_[0, turned.astype(int)]) == 1)
        for r in range(1, run.max() + 1):
            members = (np.flatnonzero((run == r) & turned) + shift) % 36
            yield vivid & np.isin(bins, members), "vivid"
    yield dark, "dark"
    yield ~vivid & ~dark, "light"


def ranges(hsv, margin):
    """One colour range for each kind that holds enough of the points."""
    found = []
    for pick, name in kinds(hsv):
        if pick.mean() < SHARE:
            continue
        mine = hsv[pick]
        middle = math.degrees(np.angle(np.exp(1j * np.radians(mine[:, 0])).mean()))
        off = (mine[:, 0] - middle + 180) % 360 - 180
        (h0, s0, v0), (h1, s1, v1) = np.percentile(np.c_[off, mine[:, 1:]], [3, 97], axis=0)
        # The darker a colour, the less its hue holds in other light.
        turn = 10 * margin * (1 + 6 * max(1 - float(np.median(mine[:, 2])) / 0.35, 0))
        h0, h1 = h0 - turn, h1 + turn
        row = {"h": [(middle + h0) % 360, (middle + h1) % 360] if h1 - h0 < 350 else [0, 360]}
        row["s"] = [max(s0 - 0.15 * margin, 0), min(s1 + 0.15 * margin, 1)]
        row["v"] = [v0 * (1 - 0.5 * margin), min(v1 + 0.5 * margin, 1)]
        if name != "vivid":
            row["h"] = [0, 360]
        if name == "dark":
            row.update(s=[0, 1], v=[0, min(v1 + 0.2 * margin, 1)])
        found.append({**row, "share": pick.mean()})
    return found


def _tighten(color, mine, other):
    """Cut a range's ends where that sheds many foreign points for few of the object's own."""
    color = json.loads(json.dumps(color))

    def inside(points):
        return see._match(points, [color]) >= 0

    mine, start = mine[inside(mine)], inside(mine).sum()
    for _ in range(24):
        other = other[inside(other)]
        if len(other) < SPARE * start or len(mine) < 0.7 * start:
            break
        best = None
        for key, axis in (("h", 0), ("s", 1), ("v", 2))[
            color["h"] == [0, 360] :
        ]:  # a grey has no hue
            a = (mine[:, 0] - color["h"][0]) % 360 if key == "h" else mine[:, axis]
            b = (other[:, 0] - color["h"][0]) % 360 if key == "h" else other[:, axis]
            for low in (True, False):
                for cut in (0, 2, 5):
                    at = np.percentile(a, cut if low else 100 - cut)
                    shed = (b < at if low else b > at).sum()
                    lost = (a < at if low else a > at).sum()
                    gain = shed / (lost + 0.005 * start)
                    if shed > 0.05 * len(other) and gain > 3 and (not best or gain > best[0]):
                        best = gain, key, low, at
        if not best:
            break
        _, key, low, at = best
        if key == "h":
            at = (color["h"][0] + at) % 360
        color[key][0 if low else 1] = float(at)
        mine = mine[inside(mine)]
    return color


def colours(looks, other):
    """Ranges as wide as the rest of the scenes allow, so that other light still falls in them."""
    mine, found, spread = np.concatenate(looks), [], []
    for color in ranges(mine, 1.0):
        color = _tighten(color, mine, other)
        own = (see._match(mine, [color]) >= 0).sum()
        if own >= SHARE * len(mine):
            row = {"h": [round(v) for v in color["h"]]}
            row["s"] = [math.floor(100 * color["s"][0]) / 100, math.ceil(100 * color["s"][1]) / 100]
            row["v"] = [math.floor(100 * color["v"][0]) / 100, math.ceil(100 * color["v"][1]) / 100]
            if row["h"] == [0, 360]:
                del row["h"]
            found.append(row)
            spread.append((see._match(other, [color]) >= 0).sum() / own)
    # A colour that the scene holds mostly elsewhere says little, when another one sets the object apart.
    most = max(COMMON, min(spread, default=0))
    found = [row for row, foreign in zip(found, spread, strict=True) if foreign <= most]
    # Ranges may overlap. The locator counts a pixel for the first one that holds it, and so do the shares.
    while found:
        shares = np.array(
            [
                np.bincount(see._match(m, found) + 1, minlength=len(found) + 1)[1:] / len(m)
                for m in looks
            ]
        )
        if len(found) == 1 or shares.max(0).min() >= SHARE:
            break
        del found[int(np.argmin(shares.max(0)))]
    if len(looks) == 1:
        return [
            {**row, "share": round(float(v), 2)} for row, v in zip(found, shares[0], strict=True)
        ]
    low, high = shares.min(0), shares.max(0)
    return [
        {**row, "share": [round(float(a), 2), round(float(b), 2)]}
        for row, a, b in zip(found, low, high, strict=True)
    ]


def _reach(xyz, hsv, seed, palette):
    """The connected piece in these colours that holds the seed, with the patches that belong to it."""
    match = see._match(hsv, palette) >= 0
    index, rest = np.flatnonzero(match), np.flatnonzero(~match)
    groups = [index[g] for g in see._groups(xyz[index])]
    piece = max(groups, key=lambda g: np.isin(seed, g).sum())
    # Other colours belong too when they are a small patch on the piece, or stand right under or over it.
    solid, plan = see.cKDTree(xyz[piece]), see.cKDTree(xyz[piece, :2])
    patches = [rest[g] for g in see._groups(xyz[rest])]
    patches = [g for g in patches if solid.query(xyz[g])[0].min() < see.EDGE]
    patches = [
        g
        for g in patches
        if len(g) < 0.5 * len(piece) or (plan.query(xyz[g, :2])[0] < 0.008).mean() > 0.8
    ]
    return np.concatenate([piece, *patches])


def _grow(xyz, hsv, seed):
    """Recolour the piece from what it holds until it stops growing."""
    piece = _reach(xyz, hsv, seed, ranges(hsv[seed], 0.5))
    for _ in range(8):
        for margin in (0.5, 0.25, 0.0):
            grown = _reach(xyz, hsv, seed, ranges(hsv[piece], margin))
            # A sudden jump means that the colours now reach into whatever touches the object.
            if len(grown) < LEAK * len(piece):
                break
        else:
            break
        done = len(grown) < 1.03 * len(piece)
        piece = max(piece, grown, key=len)
        if done:
            break
    return piece


def _walls(xyz, hsv, at):
    """A container's own points: the colours that run round its rim, whatever lies in it or beside it."""
    best = None
    for group in see._groups(xyz):
        rim = see._rim(xyz[group], None) if len(group) >= 100 else None
        if rim is None or rim["coverage"] < 0.5 or rim["close"] < 0.4:
            continue
        # What lies in the container has an outline too. The container's is the widest round the point.
        if np.hypot(*(rim["centre"] - at)) < rim["half"][1] and (
            best is None or rim["half"].prod() > best[1]["half"].prod()
        ):
            best = group, rim
    if best is None:
        raise ValueError(f"no rim found round {tuple(at)}")
    group, rim = best
    c, s = math.cos(rim["yaw"]), math.sin(rim["yaw"])
    local = (xyz[group, :2] - rim["centre"]) @ np.array([[c, -s], [s, c]]) / rim["half"]
    out = np.hypot(*local.T) if rim["round"] else np.abs(local).max(1)
    sector = ((np.arctan2(local[:, 1], local[:, 0]) + math.pi) / (2 * math.pi) * 36).astype(
        int
    ) % 36
    low = xyz[group, 2] < rim["rim"] + 0.006
    keep = []
    wall = low & (out > 0.8) & (out < 1.03)
    for colour in ranges(hsv[group[wall]], 0.5):
        same = wall & (see._match(hsv[group], [colour]) >= 0)
        if len(np.unique(sector[same])) >= 20:
            keep.append(colour)
    inside = low & (out < 1.03) & (see._match(hsv[group], keep) >= 0)
    return group[inside], rim


def _look(observation, at, kind, radius_m):
    """The object's points in one observation: its colours, its box, and the colours of the rest."""
    views = see._views(observation)
    plane, _ = see._stand(views)
    xyz = np.concatenate([v["xyz"][v["above"]] for v in views])
    hsv = np.concatenate([v["hsv"][v["above"]] for v in views])
    at = np.asarray(at, float)[:2]
    if kind == "container":
        piece, rim = _walls(xyz, hsv, at)
        support = float(plane[:2] @ rim["centre"] + plane[2])
        box = {**rim, "top": rim["rim"], "bottom": support}
    else:
        away = np.hypot(*(xyz[:, :2] - at).T)
        seed = np.argsort(away)[:40]
        if away[seed[-1]] > 0.05:
            raise ValueError(f"nothing stands on the table near {tuple(at)}")
        # The point is on the object as seen from above, so on the highest surface there.
        height = see._height(xyz[seed], plane)
        seed = seed[height > np.percentile(height, 90) - 0.015]
        if radius_m:
            group = max(see._groups(xyz), key=lambda g: np.isin(seed, g).sum())
            piece = group[away[group] < radius_m]
        else:
            piece = _grow(xyz, hsv, seed)
        box = see._box(xyz[piece], plane, np.delete(xyz, piece, 0))
    return hsv[piece], box, np.delete(hsv, piece, 0)


def derive(observation, at, *, name="target", kind="object", radius_m=None, slack=0.12, more=()):
    """The appearance of the thing at world ``at`` = (x, y) in this observation.

    ``more`` holds further looks at it, as (observation, at) pairs. Sizes are allowed ``slack``
    either way plus 6 mm. ``near`` is left out: add it when the task says roughly where to look.
    """
    looks = [_look(o, xy, kind, radius_m) for o, xy in [(observation, at), *more]]
    sizes = []
    for _, box, _ in looks:
        size = [[s * (1 - slack) - 0.006, s * (1 + slack) + 0.006] for s in see._size(box)]
        if box.get("propped"):
            # It may lean on its edge here and lie flat elsewhere, so its middle size is open.
            size[1][1] = max(size[1][1], size[0][1] / 2)
        sizes.append(size)
    sizes = np.array(sizes)
    want = {
        "name": name,
        "kind": kind,
        "colors": colours(
            [mine for mine, *_ in looks], np.concatenate([rest for *_, rest in looks])
        ),
        "size_m": [
            [max(round(float(lo), 3), 0.0), round(float(hi), 3)]
            for lo, hi in zip(sizes[..., 0].min(0), sizes[..., 1].max(0), strict=True)
        ],
    }
    if kind == "container":
        want["shape"] = "round" if looks[0][1]["round"] else "rectangular"
        tall = [box["top"] - box["bottom"] for _, box, _ in looks]
        want["height_m"] = [
            round(min(tall) * (1 - slack) - 0.006, 3),
            round(max(tall) * (1 + slack) + 0.006, 3),
        ]
    return want


def load(prefix):
    """One observation from ``<prefix>-<camera>.npz`` files."""
    cameras = []
    for path in sorted(Path(prefix).parent.glob(Path(prefix).name + "-*.npz")):
        with np.load(path) as file:
            cameras.append(
                {
                    "name": path.stem.removeprefix(Path(prefix).name + "-"),
                    **{k: file[k] for k in ("rgb", "depth", "intrinsics")},
                    "pose": json.loads(str(file["pose"])),
                }
            )
    return {"cameras": cameras}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--frames", action="append", required=True, help="once for each look")
    parser.add_argument(
        "--at", type=float, nargs=2, action="append", required=True, metavar=("X", "Y")
    )
    parser.add_argument("--name", default="target")
    parser.add_argument("--kind", choices=["object", "container"], default="object")
    parser.add_argument("--radius", type=float)
    args = parser.parse_args()
    first, *others = zip([load(f) for f in args.frames], args.at, strict=True)
    want = derive(*first, name=args.name, kind=args.kind, radius_m=args.radius, more=others)
    print(json.dumps(want))
    for seen, _ in (first, *others):
        print("in these frames:", see.locate(seen, want)["reason"], file=sys.stderr)
