# SPDX-License-Identifier: Apache-2.0
"""Measure where a lifted object sits in a YAM hand, from the fixed RGB-D cameras.

The hand hides the middle of what it holds from a camera above it. What sticks out beside the
fingers is still seen, and its outer end is the object's own end. The object's surface as it was
measured before the pick is carried along with the hand, as if held rigidly, and then moved along
the pads and in height until its ends meet the ends that are seen now.
"""

import json
import math
from typing import TypedDict

import numpy as np
from gap import NodeContext

PAD_HALF_M = 0.019
"""Half the width of a finger pad along the pads, from the captured YAM hand."""
FINGER_M = 0.0772
"""Length of a finger from its root to the tool centre."""
MIN_SIDE = 6
"""Fewest points beside the fingers that count as one seen end."""
EDGE_M = 0.006
"""A pixel whose depth differs from a neighbour's by more than this lies on an edge, where a depth
camera mixes the object with what is behind it."""
CELL_M = 0.003
"""Both surfaces are thinned to one point for each cell of this size before their ends are compared."""
RANK = 3
"""An end is the third point from the far side, so that one or two stray points do not set it."""


class Output(TypedDict):
    route: str
    held_offset: dict
    object_offset: dict
    source: str
    shift_m: float
    along_pads_m: float
    height_m: float
    turned_deg: float
    sides: str
    seen_points: int
    centre: dict
    carried_centre: dict
    seen_offset: dict
    reason: str


def _turned(q: dict, v, back: bool = False) -> np.ndarray:
    """``v``, one vector or rows of them, turned by the unit quaternion ``q``, or turned back."""
    sign = -1 if back else 1
    w, x, y, z = q["w"], sign * q["x"], sign * q["y"], sign * q["z"]
    u = np.array([x, y, z], dtype=float)
    v = np.asarray(v, dtype=float)
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _rows(text: str) -> np.ndarray:
    rows = [[p[k] for k in "xyz"] if isinstance(p, dict) else p for p in json.loads(text or "[]")]
    return np.asarray(rows, dtype=float).reshape(-1, 3)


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
    """Whether each pixel lies in one of the colour ranges. Hue ranges may wrap."""
    found = np.zeros(hsv.shape[:-1], bool)
    for color in colors:
        lo, hi = color.get("h", (0, 360))
        hue = hsv[..., 0]
        ok = (hue >= lo) & (hue <= hi) if lo <= hi else (hue >= lo) | (hue <= hi)
        for k, name in ((1, "s"), (2, "v")):
            lo, hi = color.get(name, (0, 1))
            ok &= (hsv[..., k] >= lo) & (hsv[..., k] <= hi)
        found |= ok
    return found


def _smooth(depth: np.ndarray, edge_m: float) -> np.ndarray:
    """Pixels whose four neighbours all lie within ``edge_m`` of them in depth."""
    ok = np.ones(depth.shape, bool)
    for axis in (0, 1):
        step = np.abs(np.diff(depth, axis=axis)) < edge_m
        for pad in ((0, 1), (1, 0)):
            ok &= np.pad(step, [pad if a == axis else (0, 0) for a in (0, 1)], constant_values=True)
    return ok


def thinned(points: np.ndarray, cell: float = CELL_M) -> np.ndarray:
    """One point for each cell of a grid: two views of a surface then count alike, however many
    pixels each of them had on it."""
    _, first = np.unique(np.floor(points / cell).astype(np.int64), axis=0, return_index=True)
    return points[np.sort(first)]


def coloured_points(observation: dict, colors: list, edge_m: float = EDGE_M) -> np.ndarray:
    """World points of every fixed camera's pixels that have the colours and a measured depth."""
    cameras, found = observation["cameras"], []
    for cam in cameras.values() if isinstance(cameras, dict) else cameras:
        if "wrist" in str(cam.get("name")) or any(
            cam.get(k) is None for k in ("rgb", "depth", "intrinsics", "pose")
        ):
            continue
        depth = np.squeeze(np.asarray(cam["depth"], float))
        rgb = np.asarray(cam["rgb"], float).reshape(*depth.shape, 3)
        k = np.asarray(cam["intrinsics"], float).reshape(3, 3)
        # A view rebuilt from another camera's depth paints what it never saw pure black.
        pick = np.isfinite(depth) & (depth > 0.05) & (rgb.sum(-1) > 0) & _match(_hsv(rgb), colors)
        if edge_m:
            pick &= _smooth(np.where(np.isfinite(depth), depth, 0.0), edge_m)
        v, u = np.nonzero(pick)
        if not len(v):
            continue
        rays = np.stack([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones(len(v))], -1)
        rays = _turned(cam["pose"]["rotation"], rays)
        origin = np.array([float(cam["pose"]["position"][a]) for a in "xyz"])
        found.append(origin + rays * depth[v, u][:, None])
    return np.concatenate(found) if found else np.zeros((0, 3))


def register(seen, model, pads, side_m=PAD_HALF_M, least=MIN_SIDE):
    """How far ``model`` has to move along ``pads`` and up for its ends to meet those of ``seen``.

    Both are points relative to the hand. Only what lies further than ``side_m`` from the hand
    along ``pads`` counts, since nearer the fingers hide it. Returns the two moves, which sides
    were seen (``both``, ``plus``, ``minus`` or none), and by how much the two sides disagree.
    """
    seen, model = thinned(seen), thinned(model)
    s, m = seen @ pads, model @ pads
    moves, lifts, sides = [], [], ""
    for name, sign in (("plus", 1), ("minus", -1)):
        out = sign * s > side_m
        if out.sum() < least or len(m) < least:
            continue
        move = sign * (np.sort(sign * s[out])[-RANK] - np.sort(sign * m)[-RANK])
        moves.append(float(move))
        # The same stretch of the surface on both, so a rounded end is compared with itself.
        low = np.percentile(sign * s[out], 20)
        same = sign * (m + move) >= low
        if same.sum() >= least:
            lifts.append(float(np.percentile(seen[out, 2], 90) - np.percentile(model[same, 2], 90)))
        sides = "both" if sides else name
    if not moves:
        return 0.0, 0.0, "", 0.0
    spread = abs(moves[0] - moves[-1])
    return float(np.mean(moves)), float(np.mean(lifts)) if lifts else 0.0, sides, spread


def _heading(points) -> float | None:
    """Heading of the long axis of points seen from above, in degrees, None for a round outline."""
    xy = points[:, :2] - points[:, :2].mean(axis=0)
    if len(xy) < 30:
        return None
    values, vectors = np.linalg.eigh(xy.T @ xy)
    if values[1] < 1.3**2 * max(values[0], 1e-12):
        return None
    return math.degrees(math.atan2(vectors[1, 1], vectors[0, 1]))


def run(
    ctx: NodeContext,
    appearance_json: str,
    points_json: str,
    hand_point: dict,
    close_heading_deg: float,
    tilt_deg: float = 0.0,
    object_offset: dict | None = None,
    hand_offset: dict | None = None,
    support_z: float | None = None,
    grasp_point: dict | None = None,
    gate_m: float = 0.04,
    min_points: int = 12,
    settle_steps: int = 0,
    least_shift_m: float = 0.010,
) -> Output:
    """Look once and say where the object is in the hand, as a vector in the hand's own frame.

    ``points_json`` is the object's surface as it was seen before the pick, ``hand_point`` where
    the hand closed on it, ``close_heading_deg`` and ``tilt_deg`` the pick's grasp frame, and
    ``object_offset`` the object's centre from the hand as the pick took it to be, and
    ``grasp_point`` the point of the object the hand was sent to close on, the object's middle
    when it is not given. ``hand_offset`` is where the hand really is, seen from where the arm
    reports it; ``held_offset`` means the real hand, as the pick's and the place's values do.
    Points count when they have the
    target's colours and lie within ``gate_m`` of where a rigidly held object would be.

    Without enough of the object in view the earlier estimate stands: ``held_offset`` stays empty,
    ``object_offset`` is passed on as given and ``source`` says ``grasp``. The same holds, with
    the route ``within_error``, when the look puts the object less than ``least_shift_m`` along
    the pads from where the pick left it: that is as far as the look itself was off in simulation
    (2026-12-23: about 4 mm with two cameras, about 10 mm with one camera's depth and one end
    seen). ``seen_offset`` is then what the look said, for the record. ``centre`` is the
    object's centre in the world as measured, ``carried_centre`` the same had it not moved in the
    hand since the pick.
    """
    known = hand_offset or {"x": 0.0, "y": 0.0, "z": 0.0}
    given = {k: float((object_offset or {}).get(k, 0.0)) for k in "xyz"}
    out: Output = {
        "route": "unseen",
        "held_offset": {},
        "object_offset": given,
        "source": "grasp",
        "shift_m": 0.0,
        "along_pads_m": 0.0,
        "height_m": 0.0,
        "turned_deg": 0.0,
        "sides": "",
        "seen_points": 0,
        "centre": {},
        "carried_centre": {},
        "seen_offset": {},
        "reason": "",
    }
    model = _rows(points_json)
    if len(model) < min_points:
        return {**out, "reason": f"{len(model)} points of the object before the pick are too few"}
    if settle_steps:
        ctx.tool("robot.wait_steps", steps=settle_steps)
    frame = ctx.tool("robot.grasp_frame", close_heading_deg=close_heading_deg, tilt_deg=tilt_deg)
    pose = ctx.tool("robot.get_ee_pose")["pose"]
    hand = np.array([pose["position"][k] + known[k] for k in "xyz"])
    closed_at = np.array([float(hand_point[k]) for k in "xyz"])

    def carried(v):
        """A vector fixed in the hand at the pick, as it points now."""
        return _turned(pose["rotation"], _turned(frame["rotation"], v, back=True))

    a = math.radians(close_heading_deg)
    close = np.array([math.cos(a), math.sin(a), 0.0])
    down = np.array([0.0, 0.0, -1.0])
    t = math.radians(tilt_deg)
    # The pick's approach: straight down, leant about the closing axis.
    approach = down * math.cos(t) + np.cross(close, down) * math.sin(t)
    close_now, tips_now = carried(close), carried(approach)
    pads_now = np.cross(tips_now, close_now)

    middle = (np.percentile(model, 2, axis=0) + np.percentile(model, 98, axis=0)) / 2
    # The jaws centre the stretch they close on along their own axis, whatever the hand was off
    # by. What stays along that axis is how far the object's middle lies from that stretch: a
    # bent object's middle is not between the pads that hold one part of it.
    aimed = np.array([float(grasp_point[k]) for k in "xyz"]) if grasp_point else middle
    offset = np.array([given[k] for k in "xyz"])
    offset = offset + ((middle - aimed) @ close - offset @ close) * close
    # The surface as it lay before the pick, with its middle where that puts the object's.
    start = model - closed_at
    start[:, :2] += offset[:2] - (middle - closed_at)[:2]
    held = carried(start)
    expected = carried(offset)
    # Where the centre is now if the object has not moved in the hand since the pick.
    out["carried_centre"] = dict(zip("xyz", map(float, hand + expected), strict=True))

    reading = ctx.tool("robot.get_gripper")
    stroke = float(frame.get("stroke") or 0.0)
    opening = reading.get("position")
    measured = reading.get("measured") is True and type(opening) in (int, float) and stroke > 0
    width = float(opening) * stroke if measured else None
    colors = json.loads(appearance_json)["colors"]
    seen = coloured_points(ctx.tool("robot.get_observation"), colors)
    if support_z is not None and len(seen):
        seen = seen[seen[:, 2] > support_z + 0.015]
    seen = seen - hand
    if len(seen):
        low, high = held.min(axis=0) - gate_m, held.max(axis=0) + gate_m
        seen = seen[np.all((seen >= low) & (seen <= high), axis=1)]
    if len(seen) and width is not None:
        # The fingers themselves, for an object of their colour: outside the jaws, beside the pads.
        along, across, up = seen @ pads_now, seen @ close_now, -(seen @ tips_now)
        finger = (np.abs(along) <= PAD_HALF_M + 0.006) & (np.abs(across) >= width / 2 - 0.002)
        seen = seen[~(finger & (up > -0.004) & (up < FINGER_M))]
    out["seen_points"] = int(len(seen))
    if len(seen) < min_points:
        return {**out, "reason": f"{len(seen)} points of the object are seen near the hand"}

    move, lift, sides, spread = register(seen, held, pads_now)
    if not sides:
        return {**out, "reason": "the object is seen only between the fingers, not beside them"}
    shift = move * pads_now + np.array([0.0, 0.0, lift])
    if np.linalg.norm(shift) > gate_m:
        return {
            **out,
            "sides": sides,
            "reason": f"what is seen lies {1000 * np.linalg.norm(shift):.0f} mm from the held "
            "object, further than the gate",
        }
    now = expected + shift
    before, after = _heading(held), _heading(seen) if sides == "both" else None
    if before is not None and after is not None:
        out["turned_deg"] = float((after - before + 90) % 180 - 90)
    back = _turned(pose["rotation"], now, back=True)
    said = (
        f"{len(seen)} points beside the fingers, {sides}: the object is "
        f"{1000 * move:+.0f} mm along the pads and {1000 * lift:+.0f} mm up from where the "
        f"pick left it"
        + (f"; the two ends disagree by {1000 * spread:.0f} mm" if sides == "both" else "")
    )
    out.update(
        shift_m=float(np.linalg.norm(shift)),
        along_pads_m=float(move),
        height_m=float(lift),
        sides=sides,
        seen_offset=dict(zip("xyz", map(float, back), strict=True)),
        centre=dict(zip("xyz", map(float, hand + now), strict=True)),
    )
    if abs(move) < least_shift_m:
        # Along the pads only: the place goes by where the object is sideways, not by its height.
        return {
            **out,
            "route": "within_error",
            "reason": said + f", less than the {1000 * least_shift_m:.0f} mm along the pads the look can tell",
        }
    out.update(
        route="measured" if sides == "both" else "partial",
        held_offset=dict(zip("xyz", map(float, back), strict=True)),
        object_offset=dict(zip("xyz", map(float, now), strict=True)),
        source="camera" if sides == "both" else "camera, one end",
        reason=said,
    )
    return out
