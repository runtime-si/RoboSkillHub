# SPDX-License-Identifier: Apache-2.0
"""Measure one object or open container on a table from an observation's posed RGB-D cameras."""

import json
import math
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, QhullError, cKDTree

VOXEL = np.array([0.005, 0.005, 0.012])
"""Points in touching voxels belong together [m]. The twins' cameras sample 2.5 to 4 mm per pixel
on the table, and more thinly down a side they see at a slant, hence the taller voxel."""

LOWEST = 0.004
"""Least height that counts as standing on the table [m], raised to 3.5 sigma of the table's noise."""

EDGE = 0.006
"""Pixels this close to the target cannot be told from its own edge [m], about two pixels."""

AROUND = 0.12
"""Obstacle points are reported this far from the target's box [m]."""

INSIDE = 0.012
"""At the rim's height, a point this far inside the outline is not the rim but what lies in the
container [m]."""

OFF = 0.005
"""A point this far off a container's own surface belongs to what lies in it [m]."""

DEEP = 0.005
"""In a container means that the target's middle lies this far below the rim [m], about the error of
that height."""

LEVEL = 5.0
"""A container's rim that is further off level than this [deg] does not stand flat on the table. Level
ones measure under 0.5 deg."""

MIN_POINTS = 12
MIN_SCORE = {"object": 0.7, "container": 0.5}
"""Least score of a match. Arms and contents hide more of a container, and few things look like one."""

ALOFT = 0.12
"""Lowest seen point of something that hangs in the air rather than stands on the table or in a
container [m], unless the target itself is longer. It counts half: mostly it is a part of the arm."""

RIVAL = 0.8
"""A second match scoring this share of the best one makes the answer ambiguous."""


class Output(TypedDict):
    route: str
    target_obb: dict[str, Any] | None
    points_json: str
    obstacles_json: str
    top_z: float
    low_z: float
    support_z: float
    opening_center: dict[str, float] | None
    rim_z: float
    place: str
    below_rim: float
    hidden_fraction: float
    score: float
    table_json: str
    reason: str


def _hsv(rgb):
    """Hue in degrees, saturation and value in 0..1."""
    rgb = rgb / 255.0
    r, g, b = np.moveaxis(rgb, -1, 0)
    v = rgb.max(-1)
    c = v - rgb.min(-1)
    d = np.where(c > 0, c, 1)
    h = np.where(v == r, (g - b) / d % 6, np.where(v == g, (b - r) / d + 2, (r - g) / d + 4))
    return np.stack([60 * h, c / np.where(v > 0, v, 1), v], -1)


def _match(hsv, colors):
    """Index of the first colour range each pixel lies in, -1 for none. Hue ranges may wrap."""
    label = np.full(hsv.shape[:-1], -1)
    for i, color in reversed(list(enumerate(colors))):
        lo, hi = color.get("h", (0, 360))
        hue = hsv[..., 0]
        ok = (hue >= lo) & (hue <= hi) if lo <= hi else (hue >= lo) | (hue <= hi)
        for k, name in ((1, "s"), (2, "v")):
            lo, hi = color.get(name, (0, 1))
            ok &= (hsv[..., k] >= lo) & (hsv[..., k] <= hi)
        label[ok] = i
    return label


def _shares(colors):
    """Least and greatest share of each colour, and how much of the target none of them covers."""
    if not colors or not all("share" in c for c in colors):
        return None, 0.0
    share = np.array([np.broadcast_to(c["share"], 2) for c in colors], float)
    return share, max(1 - float(share.mean(1).sum()), 0.0)


def _views(observation):
    """Each fixed RGB-D camera as images of world points, colour and valid depth."""
    cameras = observation["cameras"]
    views = []
    for cam in cameras.values() if isinstance(cameras, dict) else cameras:
        if "wrist" in str(cam.get("name")) or any(
            cam.get(k) is None for k in ("rgb", "depth", "intrinsics", "pose")
        ):
            continue
        depth = np.squeeze(np.asarray(cam["depth"], float))
        rgb = np.asarray(cam["rgb"], float).reshape(*depth.shape, 3)
        k = np.asarray(cam["intrinsics"], float).reshape(3, 3)
        w, x, y, z = (float(cam["pose"]["rotation"][a]) for a in "wxyz")
        rot = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        origin = np.array([float(cam["pose"]["position"][a]) for a in "xyz"])
        v, u = np.indices(depth.shape)
        rays = np.stack([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones_like(depth)], -1)
        rays = rays @ rot.T
        # A view rebuilt from another camera's depth paints what it never saw pure black.
        seen = rgb.sum(-1) > 0
        known = np.isfinite(depth) & (depth > 0.05) & seen
        xyz = origin + rays * np.where(known, depth, np.nan)[..., None]
        views.append(
            {
                "xyz": xyz,
                "hsv": _hsv(rgb),
                "known": known,
                "seen": seen,
                "rays": rays,
                "at": origin,
                "step": 1 / k[0, 0],
            }
        )
    return views


def _plane(xyz, support_z):
    """The table as z = a x + b y + c, with the noise of its depth."""
    z = xyz[:, 2]
    if support_z is None:
        edges = np.arange(*np.percentile(z, [0.5, 99.5]) + [-0.01, 0.015], 0.005)
        counts = np.histogram(z, edges)[0]
        # Two bins at a time, so a table on a bin's edge counts once. The highest of the large
        # level surfaces: a wide camera may see more floor than table.
        counts = counts[:-1] + counts[1:]
        support_z = edges[np.flatnonzero(counts > 0.4 * counts.max())[-1] + 1]
    basis = np.column_stack([xyz[:, :2], np.ones(len(xyz))])
    plane, noise = np.array([0.0, 0.0, support_z]), 0.0
    for band in (0.02, 0.008, 0.005, 0.005):
        off = z - basis @ plane
        near = np.abs(off - np.median(off[np.abs(off) < 0.02])) < max(band, 3 * noise)
        if near.sum() < 200:
            break
        plane = np.linalg.lstsq(basis[near], z[near], rcond=None)[0]
        off = (z - basis @ plane)[near]
        noise = 1.4826 * np.median(np.abs(off - np.median(off)))
    return plane, noise


def _height(xyz, plane):
    return xyz[..., 2] - xyz[..., :2] @ plane[:2] - plane[2]


def _table(xyz, plane, floor):
    """The outline of the table top. Beyond it are the room and the robot's stand."""
    xy = xyz[np.abs(_height(xyz, plane)) < floor, :2]
    cell = np.floor((xy - xy.min(0)) / 0.02).astype(int)
    grid = np.zeros(cell.max(0) + 1, int)
    np.add.at(grid, tuple(cell.T), 1)
    label, n = ndimage.label(grid >= 3, np.ones((3, 3)))
    if not n:
        return None
    label = label[tuple(cell.T)]
    size = np.bincount(label, minlength=n + 1)
    size[0] = 0
    # An arm across the table cuts it in two.
    xy = xy[size[label] > 0.1 * size.max()]
    return ConvexHull(xy)


def _over(xyz, table):
    if table is None:
        return np.ones(xyz.shape[:-1], bool)
    # 2 cm past the edge still counts.
    return np.all(
        [xyz[..., 0] * a + xyz[..., 1] * b + c <= 0.02 for a, b, c in table.equations], axis=0
    )


def _stand(views, support_z=None):
    """Find the table, and mark in every view what lies over it and what stands up from it."""
    known = np.concatenate([v["xyz"][v["known"]] for v in views])[::3]
    plane, noise = _plane(known, support_z)
    floor = max(LOWEST, 3.5 * noise)
    table = _table(known, plane, floor)
    for view in views:
        view["height"] = _height(view["xyz"], plane)
        view["over"] = view["known"] & _over(np.nan_to_num(view["xyz"], nan=1e3), table)
        above = view["over"] & (view["height"] > floor) & (view["height"] < 0.6)
        # Table noise leaves single pixels; a surface has company.
        view["above"] = above & (ndimage.uniform_filter(above.astype(float), 3) > 0.4)
        # Depth is missing along edges. What lies beside a hole is the nearest thing that was measured.
        far, near = ndimage.distance_transform_edt(~view["known"], return_indices=True)
        view["beside"] = np.where(far < 6, view["height"][tuple(near)], np.inf)
    return plane, table


def _meet(view, level):
    """Where each pixel's ray reaches the given height."""
    reach = (level - view["at"][2]) / view["rays"][..., 2]
    return view["at"] + view["rays"] * reach[..., None]


def _rows(i, xyz, label, pick, filled):
    return {
        "xyz": xyz[pick],
        "label": label[pick],
        "filled": filled[pick],
        "view": np.full(pick.sum(), i),
        "pixel": np.flatnonzero(pick),
    }


def _groups(xyz):
    """Index arrays of the points joined through touching voxels, largest first."""
    if not len(xyz):
        return []
    cell = np.floor((xyz - xyz.min(0)) / VOXEL).astype(int)
    grid = np.zeros(cell.max(0) + 1, bool)
    grid[tuple(cell.T)] = True
    label = ndimage.label(grid, np.ones((3, 3, 3)))[0][tuple(cell.T)]
    order = np.argsort(label, kind="stable")
    parts = np.split(order, np.flatnonzero(np.diff(label[order])) + 1)
    return sorted(parts, key=len, reverse=True)


def _outline(xy):
    """Yaw, centre and half lengths of the plan-view box, longest side first."""
    try:
        hull = xy[ConvexHull(xy).vertices]
    except (QhullError, ValueError):
        hull = None
    yaw = 0.0
    if hull is not None:
        edges = np.roll(hull, -1, 0) - hull
        turns = np.arctan2(edges[:, 1], edges[:, 0])
        areas = []
        for t in turns:
            local = hull @ np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
            areas.append(np.prod(np.ptp(local, axis=0)))
        a, b = hull, np.roll(hull, -1, 0)
        cross = a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]
        area = cross.sum() / 2
        if area > 0.93 * min(areas):
            yaw = turns[int(np.argmin(areas))]
        else:
            # Second moments of the filled outline turn less than any one of its edges.
            mid = ((a + b) * cross[:, None]).sum(0) / (6 * area)
            a, b = a - mid, b - mid
            m = np.einsum("n,ni,nj->ij", cross, a, a) + np.einsum("n,ni,nj->ij", cross, b, b)
            m += np.einsum("n,ni,nj->ij", cross, a + b, a + b)
            value, vector = np.linalg.eigh(m)
            if value[0] < 0.8 * value[1]:
                yaw = math.atan2(vector[1, 1], vector[0, 1])
    c, s = math.cos(yaw), math.sin(yaw)
    local = xy @ np.array([[c, -s], [s, c]])
    lo, hi = np.percentile(local, [0.5, 99.5], axis=0)
    half, mid = (hi - lo) / 2, (hi + lo) / 2
    centre = np.array([c * mid[0] - s * mid[1], s * mid[0] + c * mid[1]])
    if half[1] > half[0]:
        yaw, half = yaw + math.pi / 2, half[::-1]
    return (yaw + math.pi / 2) % math.pi - math.pi / 2, centre, half


def _levels(xyz, side=0.008):
    """The height of the upper surface in each plan cell that holds enough points for one."""
    cell = np.floor(xyz[:, :2] / side).astype(int)
    _, which, count = np.unique(cell, axis=0, return_inverse=True, return_counts=True)
    order = np.lexsort((xyz[:, 2], which.ravel()))
    cells = [
        z for z in np.split(xyz[order, 2], np.cumsum(count)[:-1]) if len(z) >= min(4, count.max())
    ]
    # An upright side shares its cell with the top above it and does not count.
    return np.sort([np.median(z[z > z[-2:][0] - 0.01]) for z in cells])


def _girth(xy, yaw):
    """Width across the length, taken piece by piece, so that a bend does not count as width."""
    c, s = math.cos(yaw), math.sin(yaw)
    along, across = (xy @ np.array([[c, -s], [s, c]])).T
    part = np.floor(along / 0.01).astype(int)
    widths = [np.ptp(across[part == p]) for p in np.unique(part) if (part == p).sum() >= 4]
    # The strips at the ends of a round one are short.
    return float(np.percentile(widths, 75)) if widths else 0.0


def _axis(xyz):
    """Middle and direction of the points' longest extent, and how much it outdoes the next [variance]."""
    middle = xyz.mean(0)
    spread, axes = np.linalg.eigh(np.cov((xyz - middle).T))
    return middle, axes[:, 2], spread[2] / max(spread[1], 1e-9)


def _box(xyz, plane, around, ranges=None):
    """The whole object's box from the part of its surface that the cameras saw.

    ``around`` holds what else stands on the table, ``ranges`` the known sizes.
    """
    yaw, centre, half = _outline(xyz[:, :2])
    support = float(plane[:2] @ centre + plane[2])
    girth = _girth(xyz[:, :2], yaw)
    lowest = float(np.percentile(xyz[:, 2], 2))
    # From above only the upper part shows. An object stands on the table unless something beside it
    # can hold it up. Then it is about as thick as it is wide, or as its known size says, and reaches
    # the lowest point seen.
    propped, levels = False, _levels(xyz)
    if lowest > support + max(0.012, 0.2 * (levels[-1] - support)):
        beside = around[_height(around, plane) > 0.012]
        gap = cKDTree(xyz[:, :2]).query(beside[:, :2])[0] if len(beside) else np.zeros(0)
        # Closer than that lies the rest of itself, such as the pale body under a pen's cap.
        propped = ((gap > 0.006) & (gap < 0.02)).sum() >= MIN_POINTS
        # So does one whose top is higher than it is long.
        propped |= bool(ranges) and levels[-1] - support > ranges[0][1] + 0.01
    if _slim(ranges) and ranges[0][0] < levels[-1] - support < ranges[0][1]:
        # The top of a slim one that is as high as it is long: it stands on its end.
        propped &= 2 * half[0] > ranges[1][1]
    # A slim one that slopes leans on something, even when its low end comes near the table.
    if _slim(ranges) and not propped:
        # Too short a piece, such as the cap of an upright pen, does not tell.
        _, axis, long = _axis(xyz)
        enough = np.ptp(xyz @ axis) > ranges[0][0] / 2
        propped = enough and long > 10 and 0.2 < abs(axis[2]) < 0.97
    # A noisy cell or two do not set the height, the end of a stem hardly does.
    top = float(levels[-1] if propped else levels[-min(3, 1 + len(levels) // 8)])
    if propped and ranges:
        girth = float(np.clip(girth, *ranges[2]))
    crest, slope = top, 0.0
    if propped and half[0] > 1.5 * half[1]:
        # Propped against something, a long one slopes along its length, and may sag between its ends.
        along = xyz[:, :2] @ [math.cos(yaw), math.sin(yaw)]
        slope = float(np.polyfit(along, xyz[:, 2], 1)[0])
        part = np.floor(along / 0.01).astype(int)
        parts = [xyz[part == p, 2] for p in np.unique(part) if (part == p).sum() >= 4]
        crest = min((float(np.percentile(z, 90)) for z in parts), default=top)
    deep = girth
    if ranges and ranges[0][0] < 1.5 * ranges[1][0] and 2 * half[1] < ranges[1][0]:
        # A disc or a ring that shows its edge stands on it.
        deep = sum(ranges[1]) / 2
    bottom = max(support, min(lowest, crest - deep)) if propped else support
    box = {
        "yaw": yaw,
        "centre": centre,
        "half": half,
        "girth": girth,
        "propped": propped,
        "slope": slope,
    }
    return {**box, "top": top, "bottom": bottom, "support": support}


def _centre(box, xyz, views, outlines):
    """Move the box to the middle of the target's outline in the images, and widen it to match.

    Something tall and slim keeps the middle of its own points: its top shows whole from above, and
    how far down its side is matched would shift the outline.

    A camera sees no surface past the point where its rays graze the object, and depth is missing
    first along edges, so points alone put a round object several millimetres too near the camera.
    Its outline in the image is whole. For a body with a centre of symmetry the middle of that
    outline is where the centre projects, half way up the body.
    """
    if box["top"] - box["bottom"] > 3 * box["half"][0] or abs(box["slope"]) > 0.9:
        return {**box, "half": box["half"] + 0.001}
    c, s = math.cos(box["yaw"]), math.sin(box["yaw"])
    turn = np.array([[c, -s], [s, c]])
    rise, long = box["slope"] * turn[:, 0], box["half"][0] > 1.5 * box["half"][1]
    if box["propped"]:
        # The part seen of a round body lies on average pi/4 of its radius above its middle.
        level = (xyz[:, 2] - (xyz[:, :2] - box["centre"]) @ rise).mean() - 0.39 * box["girth"]
    else:
        level = (box["top"] + box["bottom"]) / 2
    middles, sizes, weights = [], [], []
    # A view where something cuts off part of the outline serves only when no other is whole.
    limit = max(0.1, min((hidden for *_, hidden in outlines), default=1.0))
    for view, mask, hidden in outlines:
        if hidden > min(limit, 0.35):
            continue
        rays = view["rays"][mask]
        over = view["at"][2] - level - (view["at"][:2] - box["centre"]) @ rise
        reach = over / (rays[:, :2] @ rise - rays[:, 2])
        local = (view["at"][:2] + rays[:, :2] * reach[:, None]) @ turn
        lo, hi = np.percentile(local, [0.5, 99.5], axis=0)
        tilt = (box["centre"] - view["at"][:2]) / (view["at"][2] - level)
        pitch = np.linalg.norm([*tilt, 1]) * (view["at"][2] - level) * view["step"]
        reach = (hi - lo + pitch) / 2
        lean = np.abs(tilt @ turn)
        # The outline is wider than the body along the slant: by its height for upright sides,
        # by the slant's secant for a ball. Take the narrower that still holds the points seen.
        upright = reach - lean * (box["top"] - box["bottom"]) / 2
        ball = reach / np.sqrt(1 + lean**2)
        middles.append((lo + hi) / 2)
        sizes.append(
            np.where(upright > box["half"] - 0.002, upright, np.maximum(ball, box["half"]))
        )
        weights.append(1 / (0.02 + tilt @ tilt))
    if not weights:
        return box
    middle = np.average(middles, 0, weights)
    half = np.average(sizes, 0, weights)
    if box["propped"] and long:
        # The raised end looks longer than the low one. Both ends show from above, so the points hold.
        middle[0], half[0] = box["centre"] @ turn[:, 0], box["half"][0]
    yaw = box["yaw"]
    if half[1] > half[0]:
        yaw, half = (yaw + math.pi) % math.pi - math.pi / 2, half[::-1]
    return {**box, "centre": turn @ middle, "half": half, "yaw": yaw}


def _obb(box):
    x, y = box["centre"]
    return {
        "center": {"x": float(x), "y": float(y), "z": (box["top"] + box["bottom"]) / 2},
        "extent": {
            "x": float(box["half"][0]),
            "y": float(box["half"][1]),
            "z": max(box["top"] - box["bottom"], 0.0) / 2,
        },
        "orientation": {
            "w": math.cos(box["yaw"] / 2),
            "x": 0.0,
            "y": 0.0,
            "z": math.sin(box["yaw"] / 2),
        },
    }


def _size(box):
    """Three side lengths, longest first, so a fallen object still has the size it had standing."""
    thick = box["girth"] if box.get("propped") else box["top"] - box["bottom"]
    length = 2 * box["half"][0] * math.hypot(1, box.get("slope", 0.0))
    return sorted([length, 2 * box["half"][1], thick], reverse=True)


def _size_fit(box, ranges, hidden=0.0):
    fit = 1.0
    if ranges and box.get("propped"):
        # Leaning on something it may be turned about its length, and show its narrow side.
        ranges = [ranges[0], [ranges[2][0], ranges[1][1]], ranges[2]]
    for have, (lo, hi) in zip(_size(box), ranges or [], strict=False):
        have = max(have, 1e-4)
        # What an arm or missing depth covers makes an object look smaller, never larger.
        off = math.log(have / hi) if have > hi else max(math.log(lo / have), 0) * (1 - hidden)
        fit *= math.exp(-((off / 0.35) ** 2))
    return fit


def _pieces(xyz, want, plane, around):
    """Matching points as candidate objects, joining what an occluder cut and parting what touches."""
    groups = [g for g in _groups(xyz) if len(g) >= MIN_POINTS][:12]
    ranges = want.get("size_m")
    if not ranges:
        return groups
    longest, container = ranges[0][1], want.get("kind") == "container"

    def fitting(group):
        return _size_fit(_box(xyz[group], plane, around, ranges), ranges)

    whole = []
    for group in groups:
        parts = [group]
        if 2 * _outline(xyz[group, :2])[2][0] > 1.25 * longest:
            cell = np.floor(xyz[group, :2] / 0.004).astype(int)
            cell -= cell.min(0) - 1
            mask = np.zeros(cell.max(0) + 2, bool)
            mask[tuple(cell.T)] = True
            depth = ndimage.distance_transform_edt(ndimage.binary_closing(mask))
            for inside in range(1, int(depth.max())):
                cores, n = ndimage.label(depth > inside)
                sizes = np.bincount(cores.ravel(), minlength=n + 1)[1:]
                if (sizes >= 0.2 * sizes.sum()).sum() > 1:
                    near = ndimage.distance_transform_edt(cores == 0, return_indices=True)[1]
                    label = cores[tuple(near)][tuple(cell.T)]
                    parts = [group[label == i + 1] for i in range(n)]
                    break
        whole += [p for p in parts if len(p) >= MIN_POINTS]
    fits = [fitting(g) for g in whole]
    # Depth often misses two sides of a box, which leaves the other two far apart.
    reach = longest if container else 0.04
    while len(whole) > 1:
        best = None
        for i in range(len(whole)):
            for j in range(i):
                small, large = sorted((whole[i], whole[j]), key=len)
                away = cKDTree(xyz[large, :2]).query(xyz[small, :2])[0]
                # Pieces of a rim belong together, and so do two parts of one post.
                gap, joined = away.min(), container or np.percentile(away, 90) < 0.005
                if (
                    gap > reach
                    or (best and gap >= best[0])
                    or (max(fits[i], fits[j]) > 0.8 and not joined)
                ):
                    continue
                both = np.concatenate([whole[i], whole[j]])
                fit = fitting(both)
                # One stretch of either can measure like the whole of it.
                if fit > max(fits[i], fits[j]) * (0.9 if joined else 1):
                    best = gap, i, j, both, fit
        if not best:
            break
        _, i, j, both, fit = best
        whole[i], fits[i] = both, fit
        del whole[j], fits[j]
    return whole


def _outlines(views, view, pixel, height):
    """The target's mask in every view that shows it, with the share of its outline that is cut off.

    Cut off means that something nearer, the image border or a part never seen lies beside it.
    """
    found = []
    for i, cam in enumerate(views):
        mine = view == i
        if mine.sum() < MIN_POINTS:
            continue
        shape = cam["known"].shape
        mask, level = np.zeros(shape, bool), np.full(shape, -np.inf)
        mask.flat[pixel[mine]] = True
        level.flat[pixel[mine]] = height[mine]
        level = ndimage.grey_dilation(level, 5)
        mask = ndimage.binary_closing(np.pad(mask, 2), iterations=1)[2:-2, 2:-2]
        mask = ndimage.binary_fill_holes(mask)
        # A pixel or two that stick out are noise, unless the target itself is that thin.
        smooth = ndimage.binary_opening(mask)
        mask = smooth if smooth.sum() > 0.9 * mask.sum() else mask
        ring = ndimage.binary_dilation(mask) & ~mask
        cut = (cam["beside"] > level + 0.01) | ~cam["seen"]
        border = mask[0].sum() + mask[-1].sum() + mask[:, 0].sum() + mask[:, -1].sum()
        found.append((cam, mask, float((cut[ring].sum() + border) / max(ring.sum() + border, 1))))
    return found


def _continue(box, outlines, ranges):
    """Lengthen a slim target whose end goes under something, up to its known length.

    Returns the box and the share of the known length that shows, 1 when both ends do.
    """
    along = np.array([math.cos(box["yaw"]), math.sin(box["yaw"])])
    level, long, ends = (box["top"] + box["bottom"]) / 2, box["half"][0], set()
    for view, mask, hidden in outlines:
        # Depth is often missing along edges, so look a few pixels past the end.
        band = ndimage.binary_dilation(mask, iterations=7) & ~mask & view["known"]
        band &= (np.nan_to_num(view["height"]) > level - box["support"] + 0.01) & ~view.get(
            "shell", mask
        )
        # Where depth is missing all along the edges, the outline tells nothing about the ends.
        if hidden > 0.35 or not band.any():
            continue
        away = _meet(view, level)[band][:, :2] - box["centre"]
        at, off = away @ along, np.abs(away @ [-along[1], along[0]])
        for side in (-1, 1):
            if ((at * side > long - 0.004) & (off < box["half"][1] + 0.004)).sum() >= 2:
                ends.add(side)
    tilt = math.hypot(1, box["slope"])
    shows, missing = 2 * long * tilt / np.mean(ranges[0]), np.mean(ranges[0]) / tilt - 2 * long
    if not ends or missing <= 0:
        return box, 1.0
    centre = box["centre"] + along * sum(ends) * missing / 2
    return {**box, "centre": centre, "half": box["half"] + [missing / 2, 0]}, shows


def _rim(xyz, ranges, shape=None):
    """Fit a circle and a rectangle to the highest band round a container, and keep the closer one."""
    if len(xyz) < 60:
        return None
    _, centre, half = _outline(xyz[:, :2])

    def sectors(points, middle):
        turn = np.arctan2(points[:, 1] - middle[1], points[:, 0] - middle[0])
        return ((turn + math.pi) / (2 * math.pi) * 72).astype(int) % 72

    sector = sectors(xyz, centre)
    reach = np.hypot(*(xyz[:, :2] - centre).T)
    tops = []
    for i in range(72):
        mine = np.flatnonzero(sector == i)
        if len(mine) >= 4:
            outer = mine[reach[mine] > 0.8 * np.percentile(reach[mine], 98)]
            tops.append(np.percentile(xyz[outer, 2], 90))
    if len(tops) < 12:
        return None
    # Depth goes missing along a rim, and there the highest points left lie down the wall.
    rim_z = float(np.percentile(tops, 80))
    band = xyz[np.abs(xyz[:, 2] - rim_z) < 0.006]
    band = band[np.hypot(*(band[:, :2] - centre).T) > 0.6 * half[1]]
    if len(band) < 30:
        return None
    xy = band[:, :2]

    def outermost(xy):
        turn = sectors(xy, centre)
        order = np.lexsort((np.hypot(*(xy - centre).T), turn))
        return order[np.flatnonzero(np.diff(turn[order], append=-1))]

    # Contents may reach the rim's height in its own colours. The rim goes round them, so the outermost
    # points in each direction are fitted first, and then what lies well inside that is left out. It
    # goes round the floor and the wall too, which holds it where its own depth is missing.
    main = xyz[_groups(xyz)[0], :2]
    first, edge = outermost(xy), main[outermost(main)]

    def circle(p, xy=xy):
        return np.hypot(xy[:, 0] - p[0], xy[:, 1] - p[1]) - p[2]

    def rectangle(p, xy=xy):
        c, s = math.cos(p[2]), math.sin(p[2])
        d = np.abs((xy - p[:2]) @ np.array([[c, -s], [s, c]])) - p[3:5]
        return np.where((d > 0).any(1), np.hypot(*np.maximum(d, 0).T), d.max(1))

    # The known size holds a side in place where an arm or the contents hide it.
    side = [[r[0] / 2 * 0.95, r[1] / 2 * 1.05] for r in (ranges or [[0.02, 1.2]] * 3)[:2]]
    fits = []
    yaw = _outline(xy)[0]
    starts = [(circle, [*centre, half.mean()], [(side[1][0], side[0][1])])]
    starts += [(rectangle, [*centre, yaw + turn, *half], side) for turn in (0, math.pi / 4)]
    if shape:
        starts = [s for s in starts if (s[0] is circle) == (shape == "round")]
    for residual, start, sizes in starts:
        free = len(start) - len(sizes)
        lo = np.array([-np.inf] * free + [s[0] for s in sizes])
        hi = np.array([np.inf] * free + [s[1] for s in sizes])
        p, pick = start, first
        for _ in range(4):
            p = least_squares(
                lambda p, xy, off=residual: np.r_[off(p, xy), np.maximum(off(p, edge), 0)],
                np.clip(p, lo + 1e-6, hi - 1e-6),
                bounds=(lo, hi),
                loss="soft_l1",
                f_scale=0.002,
                args=(xy[pick],),
            ).x
            off = residual(p)
            pick = off > -INSIDE
            if pick.sum() < 12:
                break
        fits.append((np.minimum(np.abs(off), 0.01).mean(), residual, p, off))
    _, residual, p, off = min(fits, key=lambda f: f[0])
    on = np.abs(off) < 0.006
    if on.sum() < 30:
        return None
    coverage = len(np.unique(sectors(band[on], p[:2]))) / 72
    # What stands as high as the rim well inside it counts against a container only as far as it fills
    # the opening: a block does, an apple in a bowl does not.
    within = (off < -INSIDE).sum()
    filled = within / max((residual(p, xyz[:, :2]) < -INSIDE).sum(), 1)
    grow = float(np.percentile(off[on], 95))
    half = np.array([p[2], p[2]]) if residual is circle else p[3:5]
    yaw = 0.0 if residual is circle else p[2]
    half = half + grow
    if half[1] > half[0]:
        yaw, half = yaw + math.pi / 2, half[::-1]
    return {
        "round": residual is circle,
        "yaw": (yaw + math.pi / 2) % math.pi - math.pi / 2,
        "centre": p[:2],
        "half": half,
        "rim": float(np.percentile(band[on, 2], 75)),
        "coverage": coverage,
        "close": float(on.sum() / (len(off) - within * (1 - filled))),
    }


def _inward(xy, box):
    """How far inside a container's outline each plan position lies [m], negative outside."""
    if box["round"]:
        return box["half"].mean() - np.hypot(*(xy - box["centre"]).T)
    c, s = math.cos(box["yaw"]), math.sin(box["yaw"])
    return (box["half"] - np.abs((xy - box["centre"]) @ np.array([[c, -s], [s, c]]))).min(1)


def _tilt(xyz, box):
    """How far the container's rim is off level [deg], from the highest points round its outline."""
    off = xyz[:, :2] - box["centre"]
    near = np.abs(_inward(xyz[:, :2], box)) < 0.012
    part = np.floor(np.degrees(np.arctan2(off[:, 1], off[:, 0])) / 10).astype(int)
    tops = [near & (part == p) for p in np.unique(part)]
    tops = [xyz[m][np.argsort(xyz[m, 2])[-3]] for m in tops if m.sum() >= 6]
    if len(tops) < 12:
        return 0.0
    tops = np.array(tops)
    keep = np.ones(len(tops), bool)
    for _ in range(3):
        basis = np.c_[tops[:, :2], np.ones(len(tops))]
        plane = np.linalg.lstsq(basis[keep], tops[keep, 2], rcond=None)[0]
        # What hangs over the rim, or a stretch of it that is hidden, stands off the rest.
        miss = np.abs(tops[:, 2] - basis @ plane)
        keep = miss <= max(np.percentile(miss, 70), 0.004)
    return float(np.degrees(np.arctan(np.hypot(*plane[:2]))))


def _set_shell(views, box):
    """Mark a container's own surface in every view.

    Its floor and wall are the lowest surface seen at each distance from the rim, and fall towards the
    middle. A shadow or a coloured rim line lies on that surface. What lies in the container stands
    off it, so the two need no colour to be told apart.
    """
    # Its floor may lie too low to stand out from the table.
    step, xyz = 0.004, np.concatenate([v["xyz"][v["over"]] for v in views])
    inward = _inward(xyz[:, :2], box)
    # An outline that is a few millimetres off lets in some of the table beside it.
    inside = (inward > 0.016) | (xyz[:, 2] > box["support"] + LOWEST)
    xyz, inward = xyz[inside], inward[inside]
    ring, levels = np.floor(inward / step), np.full(int(box["half"].min() / step) + 1, np.nan)
    # The rim stands for the outermost rings.
    levels[:2] = box["rim"]
    for i in range(2, len(levels)):
        mine = xyz[ring == i, 2]
        if len(mine) >= 8:
            levels[i] = np.percentile(mine, 10)
    known = np.flatnonzero(np.isfinite(levels))
    levels = np.interp(np.arange(len(levels)), known, levels[known])
    levels = np.minimum.accumulate(np.minimum(levels, box["rim"]))
    at = np.arange(-0.012, box["half"].min(), 0.001)
    height = np.where(
        at < step, box["rim"], np.interp(at, (np.arange(len(levels)) + 0.5) * step, levels)
    )
    box["curve"], own = np.c_[at, height], []
    for view in views:
        flat = view["xyz"].reshape(-1, 3)
        near = view["above"].ravel() & (_inward(np.nan_to_num(flat[:, :2], nan=1e3), box) > -0.012)
        near[near] = _shell_off(flat[near], box) < OFF
        view["shell"] = near.reshape(view["above"].shape)
        own.append(flat[near])
    box["xyz"] = np.concatenate(own)


def _shell_off(xyz, box):
    """How far above a container's own surface each point lies [m], 0 on it or under it."""
    inward, curve = _inward(xyz[:, :2], box), box["curve"]
    off = cKDTree(curve).query(np.c_[inward, xyz[:, 2]])[0]
    return np.where(xyz[:, 2] < np.interp(inward, *curve.T), 0, off)


def _thin(xyz, most=400):
    """At most this many points, spread evenly over the surface."""
    size = 0.003
    while len(xyz) > most:
        cell = np.floor(xyz / size).astype(int)
        first = np.unique(cell, axis=0, return_index=True)[1]
        if len(first) <= most:
            xyz = xyz[np.sort(first)]
        size *= 1.15
    return xyz


def _json(xyz):
    return json.dumps(np.round(_thin(xyz), 4).tolist())


def _covered(xy, side=0.005):
    """Plan area of the points themselves, and of the hull round them [m2]."""
    cell = np.floor((xy - xy.min(0)) / side).astype(int) + 1
    grid = np.zeros(cell.max(0) + 2, bool)
    grid[tuple(cell.T)] = True
    try:
        hull = ConvexHull(xy).volume
    except (QhullError, ValueError):
        hull = 0.0
    return ndimage.binary_closing(grid).sum() * side**2, hull


def _slim(ranges):
    return bool(ranges) and ranges[0][0] >= 3 * ranges[1][1]


def _over_it(points, spot, level):
    """Whether something stands over a spot, higher than the level given."""
    near = np.hypot(*(points[:, :2] - spot[:2]).T) < 0.006
    return (points[near, 2] > level + 0.008).sum() >= 3


def _along(xyz, others, ranges):
    """Unmatched points that carry on a slim target's length, as the pale body of a dark-capped pen.

    Also says whether the target's own points may lie above one another: not for one that lies down.
    """
    middle, own, long = _axis(xyz)
    if not _slim(ranges):
        return np.zeros(0, int), True
    room, wide = ranges[0][1], ranges[1][1] / 2 + 0.002
    axes = [own]
    if long < 5:
        # A cap or a label alone does not tell the direction. Try those towards the points around it.
        way = others - middle
        far = np.linalg.norm(way, axis=1)
        way = way[(far > 0.02) & (far < 0.06)]
        axes = way[:: max(len(way) // 150, 1)]
        axes = axes / np.linalg.norm(axes, axis=1)[:, None]
    else:
        off = np.linalg.norm(xyz - middle - ((xyz - middle) @ own)[:, None] * own, axis=1)
        wide = np.percentile(off, 95) + 0.002
    best, most, upright = np.zeros(0, int), 0.0, True
    for axis in axes:
        at = (others - middle) @ axis
        off = np.linalg.norm(others - middle - at[:, None] * axis, axis=1)
        mine = (xyz - middle) @ axis
        low, high, kept = mine.min(), mine.max(), []
        near = np.flatnonzero((off < wide) & (np.abs(at) < room))
        for i in near[np.argsort(np.maximum(low - at[near], at[near] - high))]:
            # Outwards from both ends, no longer than known, and with no gap but under something.
            gap = max(low - at[i], at[i] - high)
            if max(high, at[i]) - min(low, at[i]) > room or gap > 0.045:
                continue
            if gap > 0.008:
                spot = middle + axis * (at[i] - gap / 2 * np.sign(at[i]))
                if not _over_it(others, spot, spot[2]):
                    continue
            low, high = min(low, at[i]), max(high, at[i])
            kept.append(i)
        # The same tube along a wider thing has as much beside it as in it.
        beside = ((off > wide) & (off < 2 * wide) & (at > low) & (at < high)).sum()
        reach = (high - low) * (1 - 3 * beside / (len(kept) + len(xyz)) if long < 5 else 1)
        if reach > most:
            best, most, upright = np.array(kept, int), reach, abs(axis[2]) > 0.9
    return best, upright


def _own(xyz, others, want, fitting):
    """Unmatched points that belong to the target: a stem, a highlight, a shaded or a pale side."""
    own = [np.zeros(0, int)]
    if _shares(want["colors"])[1] > 0.15:
        # The colours cover only a part of it. The rest carries on its length, or stands right under
        # or over that part.
        rest, upright = _along(xyz, others, want.get("size_m"))
        own.append(rest)
        if upright:
            own.append(np.flatnonzero(cKDTree(xyz[:, :2]).query(others[:, :2])[0] < 0.004))
    reach = want["size_m"][0][1] if want.get("size_m") else 2 * _outline(xyz[:, :2])[2][0]
    near = np.setdiff1d(np.flatnonzero(cKDTree(xyz).query(others)[0] < reach), np.concatenate(own))
    fit, whole = fitting(xyz), _covered(xyz[:, :2])[1]
    for group in _groups(others[near]):
        group = near[group]
        away = cKDTree(xyz).query(others[group])[0]
        if away.min() > 0.008 or len(group) > len(xyz):
            continue
        # It is the target's when it fills out the target's outline and the size still fits. The rim
        # of a bowl or a finger beside the target sticks out instead, or runs on.
        both = np.concatenate([xyz, others[group]])
        area, hull = _covered(others[group][:, :2])[0], _covered(both[:, :2])[1]
        if (
            away.max() < 0.95 * reach
            and hull - whole < 1.2 * area
            and fitting(both) > max(0.9 * fit, 0.01)
        ):
            xyz, whole, fit = both, hull, max(fit, fitting(both))
            own.append(group)
    return np.unique(np.concatenate(own))


def _candidates(cloud, others, want, plane, views, holder=None):
    """Every matching piece, measured and scored on colour shares and size."""
    colors, ranges = want["colors"], want.get("size_m")
    near, found, none = want.get("near"), [], np.zeros((0, 3))
    expected, _ = _shares(colors)
    for piece in _pieces(cloud["xyz"], want, plane, others["xyz"]):
        part = {k: v[piece] for k, v in cloud.items()}
        shares = np.bincount(part["label"], minlength=len(colors)) / len(piece)
        likeness = 1.0
        if expected is not None:
            low, high = expected.T / max(expected.mean(1).sum(), 1e-6)
            likeness = 1 - (np.maximum(low - shares, 0) + np.maximum(shares - high, 0)).sum() / 2
        score = math.sqrt(likeness)
        if want.get("kind") == "container":
            # What lies across the rim is no part of it.
            tall = want.get("height_m") or (ranges[2] if ranges else [0, 1])
            low = _height(part["xyz"], plane) < tall[1]
            rim = _rim(part["xyz"][~part["filled"] & low], ranges, want.get("shape"))
            if rim is None:
                continue
            support = float(plane[:2] @ rim["centre"] + plane[2])
            box = {**rim, "top": rim["rim"], "bottom": support, "support": support}
            box["tilt"] = _tilt(part["xyz"][~part["filled"]], box)
            hidden = 1 - rim["coverage"]
            score *= _size_fit(box, ranges) * rim["close"] * min(1, 2 * rim["coverage"])
        else:
            solid = part["xyz"][~part["filled"]] if (~part["filled"]).mean() > 0.5 else part["xyz"]
            specks = _own(
                solid,
                others["xyz"],
                want,
                lambda p: _size_fit(_box(p, plane, none, ranges), ranges),
            )
            part = {k: np.concatenate([v, others[k][specks]]) for k, v in part.items()}
            solid = ~part["filled"]
            if solid.mean() < 0.5:
                solid[:] = True
            around = [np.delete(others["xyz"], specks, 0), np.delete(cloud["xyz"], piece, 0)]
            if holder:
                around.append(holder["xyz"])
            box = _box(part["xyz"][solid], plane, np.concatenate(around), ranges)
            outlines = _outlines(views, part["view"], part["pixel"], _height(part["xyz"], plane))
            hidden = min((share for *_, share in outlines), default=0.0)
            box = _centre(box, part["xyz"][solid], views, outlines)
            shows = 1.0
            lies = box["half"][0] > max(1.5 * box["half"][1], (box["top"] - box["bottom"]) / 3)
            if _slim(ranges) and lies:
                box, shows = _continue(box, outlines, ranges)
            if shows < 1:
                hidden = max(hidden, 1 - shows)
                score *= _size_fit(box, ranges) * min(1, shows / 0.25)
            elif holder and _inward(box["centre"][None], holder)[0] > 0:
                score *= _held_fit(part["xyz"][solid], box, ranges, hidden, holder)
            else:
                score *= _size_fit(box, ranges, min(hidden, 0.8))
        low = float(np.percentile(_height(part["xyz"], plane), 2))
        held = holder and _inward(box["centre"][None], holder)[0] > 0 and low < holder["top"] + 0.08
        if low > max(ALOFT, ranges[0][1] if ranges else 0) and not held:
            score /= 2
        if near and math.hypot(
            box["centre"][0] - near["x"], box["centre"][1] - near["y"]
        ) > want.get("radius_m", 0.15):
            continue
        seen = part["xyz"][~part["filled"]]
        found.append(
            {
                "xyz": seen if len(seen) else part["xyz"],
                "box": box,
                "hidden": hidden,
                "score": score,
            }
        )
    return sorted(found, key=lambda f: -f["score"])


def _held_fit(xyz, box, ranges, hidden, holder):
    """How well a piece inside a container fits, when other contents may leave only a part to see.

    A cut outline says nothing about how small the piece is. What is left has to be big enough to
    judge, and to stand as far off the container's surface as the target is thick.
    """
    if not ranges:
        return 1.0
    fit = _size_fit(box, ranges, min(2.5 * hidden, 1.0))
    area = _covered(xyz[:, :2])[0] / (ranges[0][0] * max(ranges[1][0], 0.006))
    rise = np.percentile(_shell_off(xyz, holder), 95) / max(ranges[2][0], 0.006)
    return fit * min(1, area / 0.2) * min(1, rise)


def _say(item):
    x, y = item["box"]["centre"]
    size = " x ".join(f"{1000 * s:.0f}" for s in _size(item["box"]))
    return f"{size} mm at ({x:.3f}, {y:.3f}), score {item['score']:.2f}"


def _find(views, plane, table, want, holder=None):
    """Candidates for one description, best first, with the points that match and those that do not."""
    bare = ground = 0
    for view in views:
        label = _match(view["hsv"], want["colors"])
        label[~view["seen"] | (view["known"] & ~view["over"])] = -1
        above = view["above"]
        if holder:
            # The container's own surface is no part of the target, whatever its colour.
            above = above & ~view["shell"]
            label[view["shell"]] = -1
        view["label"], view["stands"], view["mine"] = label, above, above & (label >= 0)
        # Parts too low to stand out, such as a tray's floor, joined in the image to a part that does.
        low = view["over"] & ~view["above"] & (label >= 0)
        joined, n = ndimage.label(low | view["mine"])
        # A region much larger than the part that stands up is the table, not the target's foot.
        tall = np.bincount(joined[view["mine"]], minlength=n + 1)
        view["low"] = low & (np.bincount(joined[low], minlength=n + 1) < 2 * tall)[joined]
        bare += (low & ~view["low"]).sum()
        ground += (view["over"] & ~view["above"]).sum()
    # They count when the bare table does not have the target's colour itself.
    distinct = bare < 0.01 * ground
    rows, rest = [], []
    for i, view in enumerate(views):
        label, mine, xyz = view["label"], view["mine"], view["xyz"].copy()
        if distinct:
            mine = mine | view["low"]
        # Dark and shiny patches come back without depth. Give them their nearest matching neighbour's height.
        hole = ~view["known"] & (label >= 0)
        if mine.any() and hole.any():
            gap, near = ndimage.distance_transform_edt(~mine, return_indices=True)
            hole &= gap <= 3
            xyz[hole] = _meet(view, xyz[..., 2][tuple(near)])[hole]
        else:
            hole[:] = False
        rows.append(_rows(i, xyz, label, mine | hole, hole))
        rest.append(_rows(i, xyz, label, view["stands"] & (label < 0), hole))
    cloud = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    others = {k: np.concatenate([r[k] for r in rest]) for k in rest[0]}
    found = _candidates(cloud, others, want, plane, views, holder)
    least = MIN_SCORE[want.get("kind", "object")]
    if (found and found[0]["score"] >= least) or not distinct or want.get("kind") == "container":
        return found, cloud, others, False

    # Too thin for its depth to stand out, or no depth at all: go by colour alone, on the table.
    thick = want["size_m"][2][0] if want.get("size_m") else 0.0
    rows = []
    for i, view in enumerate(views):
        xyz = _meet(view, plane[2] + thick / 2)
        pick = (view["label"] >= 0) & ~view["above"] & _over(xyz, table)
        # Measured depth would have shown a thicker one.
        pick &= ~view["known"] | (thick < 0.01)
        if holder:
            pick &= (_inward(xyz.reshape(-1, 3)[:, :2], holder) < -0.01).reshape(pick.shape)
        pick &= ndimage.uniform_filter(pick.astype(float), 3) > 0.4
        xyz[..., 2] = xyz[..., :2] @ plane[:2] + plane[2] + thick
        rows.append(_rows(i, xyz, view["label"], pick, np.zeros_like(pick)))
    thin = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    none = {k: v[:0] for k, v in thin.items()}
    thin = _candidates(thin, none, want, plane, views)
    # Without depth to confirm it, its outline has to fit well.
    if thin and thin[0]["score"] >= 0.85 and thin[0]["hidden"] < 0.5:
        return thin, cloud, others, True
    return found, cloud, others, False


def _place(box, xyz, holder):
    """Where the target lies with respect to the container.

    It is in when its middle lies over the opening and below the rim. On the rim, or on top of other
    contents, its middle stands higher. The part seen of a round body lies on average about 0.36 of
    its thickness above its middle, wherever its ends bend to.
    """
    below = float(holder["rim"] - xyz[:, 2].mean() + 0.36 * _size(box)[2])
    if _inward(box["centre"][None], holder)[0] > 0:
        # Something jammed through or under a container lifts one side of it.
        inside = "in" if holder["tilt"] < LEVEL else "tilted"
        return inside if below > DEEP else "rim", below
    return "beside" if (_inward(xyz[:, :2], holder) > -0.03).any() else "away", below


def locate(
    observation: dict, want: dict, support_z: float | None = None, container: dict | None = None
) -> Output:
    """The measurement itself, on one observation already in hand."""
    name = want.get("name", "target")
    out: Output = {
        "route": "not_found",
        "target_obb": None,
        "points_json": "[]",
        "obstacles_json": "[]",
        "top_z": 0.0,
        "low_z": 0.0,
        "support_z": 0.0 if support_z is None else float(support_z),
        "opening_center": None,
        "rim_z": 0.0,
        "place": "",
        "below_rim": 0.0,
        "hidden_fraction": 0.0,
        "score": 0.0,
        "table_json": "[]",
        "reason": "",
    }
    views = _views(observation)
    if sum(int(v["known"].sum()) for v in views) < 1000:
        out["reason"] = "no fixed camera delivered colour, depth and a pose together"
        return out
    plane, table = _stand(views, support_z)
    out["support_z"] = float(plane[2])
    if table is not None:
        out["table_json"] = json.dumps(np.round(table.points[table.vertices], 3).tolist())

    holder = None
    if container:
        held = _find(views, plane, table, container)[0]
        if held and held[0]["score"] >= MIN_SCORE["container"]:
            holder = held[0]["box"]
            _set_shell(views, holder)
    found, cloud, others, flat = _find(views, plane, table, want, holder)
    if not found:
        where = " near the given place" if want.get("near") else ""
        out["reason"] = f"nothing of {name}'s colour stands on the table{where}"
        return out
    best = found[0]
    out["score"] = best["score"]
    if best["score"] < MIN_SCORE[want.get("kind", "object")]:
        out["reason"] = f"no match for {name}'s size and colours; the closest is {_say(best)}"
        return out

    box, xyz = best["box"], best["xyz"]
    out["route"] = "located"
    out["hidden_fraction"] = best["hidden"]
    out["reason"] = f"{name}: {_say(best)}, {len(xyz)} points"
    if flat:
        out["reason"] += "; its depth did not stand out, so its height is taken from its known size"
    if best["hidden"] > 0.15:
        edge = "rim" if want.get("kind") == "container" else "outline"
        out["reason"] += f"; {best['hidden']:.0%} of its {edge} is hidden"
    if holder:
        out["place"], out["below_rim"] = _place(box, xyz, holder)
        words = {
            "in": "in",
            "tilted": "in but lifting one side of",
            "rim": "over the opening but not down in",
            "beside": "beside",
            "away": "away from",
        }
        out["reason"] += f"; {words[out['place']]} the {container.get('name', 'container')}"
    opening = {"x": float(box["centre"][0]), "y": float(box["centre"][1]), "z": box["top"]}
    if want.get("kind") == "container":
        opening["z"] = out["rim_z"] = box["rim"]
    c, s = math.cos(box["yaw"]), math.sin(box["yaw"])
    turn = np.array([[c, -s], [s, c]])
    for other in found[1:]:
        # Another piece inside the same outline is no second object, nor is one of the same points.
        apart = (
            np.abs((other["box"]["centre"] - box["centre"]) @ turn)
            > box["half"] + other["box"]["half"][1] / 2
        )
        apart = apart.any()
        apart &= (cKDTree(xyz).query(other["xyz"])[0] < 0.001).mean() < 0.2
        if apart and other["score"] >= RIVAL * best["score"]:
            out["route"] = "ambiguous"
            out["reason"] = f"two matches for {name}: {_say(best)}; and {_say(other)}"
            break
    out["target_obb"] = _obb(box)
    out["top_z"], out["support_z"] = box["top"], box["support"]
    out["low_z"] = float(np.percentile(xyz[:, 2], 2))
    out["opening_center"] = opening
    out["points_json"] = _json(xyz)

    rest = [others["xyz"], cloud["xyz"][~cloud["filled"]]]
    if holder:
        rest.append(holder["xyz"])
    rest = np.concatenate(rest)
    outside = np.abs((rest[:, :2] - box["centre"]) @ turn) - box["half"]
    rest = rest[(np.hypot(*np.maximum(outside, 0).T) < AROUND) & (_height(rest, plane) > LOWEST)]
    if len(rest):
        # In plan, and in height too: what lies under or over the target is still an obstacle.
        gap = cKDTree(xyz * [1, 1, 0.5]).query(rest * [1, 1, 0.5])[0]
        rest = rest[gap > EDGE]
    out["obstacles_json"] = _json(rest)
    return out


def run(
    ctx: NodeContext, appearance_json: str, support_z: float | None = None, container_json: str = ""
) -> Output:
    """Take one observation and measure the target that ``appearance_json`` describes in it."""
    container = json.loads(container_json) if container_json else None
    return locate(
        ctx.tool("robot.get_observation"), json.loads(appearance_json), support_z, container
    )
