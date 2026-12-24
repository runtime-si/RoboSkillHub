# SPDX-License-Identifier: Apache-2.0
"""Rank top-down YAM grasps from measured surface points and return the best reachable one.

Every candidate is a pinch across a real section of the points: the band of surface the
fingers would close on, at one closing heading, station and height. The score is a product
of factors that each say what a parallel jaw with little force needs, so a low score names
its cause in ``candidates_json``. Offline trials (``prior_json``) and this run's own misses
(``history_json``) enter as counts beside that score.
"""

import json
import math
from typing import TypedDict

import numpy as np
from gap import NodeContext

FINGER = (
    # height above the tool centre (from, to), inner face's recess, outer face, half width
    (-0.0022, 0.0117, 0.0000, 0.0040, 0.0078),
    (0.0117, 0.0155, 0.0000, 0.0064, 0.0137),
    (0.0155, 0.0319, 0.0030, 0.0100, 0.0190),
    (0.0319, 0.0525, 0.0060, 0.0170, 0.0190),
    (0.0525, 0.0633, 0.0024, 0.0201, 0.0188),
    (0.0633, 0.0772, 0.0012, 0.0238, 0.0340),
)
"""One finger from tip to root in metres, from the captured YAM hand's collision boxes."""
PAD = (FINGER[0][0], FINGER[1][1])
"""The tip pad and its shoulder, the part of the finger that stands out furthest."""
SHOULDER_M = FINGER[1][1]
"""Height of the shoulder above the tool centre, the top of the second box above. From here up the
finger is recessed, by 3 mm and from 31.9 mm by 6 mm. A round object whose widest level sits in the
recess is locked over the shoulder. One held on the tip pad slides down and off."""
HELD = (
    (0.000, 0.05),
    (0.009, 0.10),
    (0.013, 0.30),
    (SHOULDER_M + 0.001, 0.80),
    (0.020, 0.85),
    (0.028, 0.95),
    (0.045, 0.95),
    (0.060, 0.80),
)
"""Share of round objects kept through lift and carry, by how far their widest level is above the
tool centre: 181 apple and banana holds in the captured twin (15 N per finger, MuJoCo's default
solver), smoothed. None was more than 50 mm above, the last value is a guess."""
HELD_UNDER_TOP = ((0.018, 0.05), (0.030, 0.95))
"""The same for a standing pen, by how far under its top the tool is: 2 of 48 kept at 18 mm, 45 of 48
at 30 mm. Held by its end it turns between the fingers."""
PALM_M = FINGER[-1][1]
"""Height of the hand's body above the tool centre: nothing between the fingers may be taller."""
BAND_M = 0.010
"""Half width of the surface band a pinch is measured on, between the pad's narrow tip and its shoulder."""
AIM_M = 0.004
"""One standard deviation of where the hand comes to stand along either axis, from the camera's error
and the arm's own arrival."""
HAND_OFF_M = 0.010
"""How far the hand may really stand from where the arm reports it, towards the arm's base. On the real station the
rim fits of 2026-12-19 read 6.8 to 9.5 mm near the marker and under 1 mm at the look pose."""
LOWEST_M = 0.004
"""Lowest tool height over the support that is asked for. The station refuses corrections under
about 3.5 mm."""
PAD_EDGE_M = 0.004
"""How much of a finger's half width does not hold a round outline: 0 to 2 mm off its middle along
the pads 10 of 12 rings were kept in the twin, at 2 to 5 mm 4 of 8, further off 1 of 13."""
ROLLS_M = 0.0105
"""How far off its middle along the pads even the widest part of a finger keeps a round object: up to
11 mm off 109 of 111 apples were kept, further off 3 of 9."""
CLEAR_M = 0.003
REACH_M = 0.50
"""How far from the shoulder a hand pointing straight down gets with its tool 0.12 m up, measured on
the captured twin's left arm. Each further 13 mm needs 5 degrees more lean, fingertips outward."""
SPARE_M = 0.008
"""How much further out the arm is also asked for each pose. The station accepts a pose that the arm meets
within 7 mm and does not say how far off it stays. At the edge of its reach the hand then stops that
much short. One that is met 8 mm further out as well is met where it is asked for."""
HALF_STROKE_M = 0.047
RELEASE_DEG = 20.0
"""How far a pitched hand stays pitched to let go. At 45 an object as wide as the jaws rests on the
lower finger, upright it can hang between both."""
APPROACH_DEG = (10.0, -15.0, -30.0, 0.0)
"""How far the fingertips point towards the arm's base in the pose above a low pinch, in the order the
arm is asked. Each joint stops short along its own direction of travel. Straightening the wrist on the
way down turns those directions round, so the hand ends at the height asked for and not 13 mm above
it. Tipped outward it reaches further."""
LOW_M = 0.020
"""Tool height over the support from which the arm corrects its own arrival, and comes down upright."""
LEGS = ("hover", "pick", "lift", "carry", "release")
STEP_M = 0.009
"""How far to move over after closing on nothing, the offset measured between the hand and its report."""
KEPT = ("held", "possible_hold", "placed", "released")
TRIALS = 4.0
"""How many trials the geometric score counts as beside a prior's or this run's real ones."""
RIM_DEEP_M = 0.018
"""How far under its top the middle of an object lies, or shows nothing, for a finger to go inside
it: the tool 12 mm under the rim, the fingertip 2.2 mm under the tool, and 4 mm to spare."""
RIM_M = 0.014
"""How far under the top a wall is measured: the part the tip pad and its shoulder close on."""
RIM_WALL_M = 0.020
"""The widest wall, seen from above, that is taken for a rim. A guess, no wall was measured."""
RIM_SWING_M = 0.090
"""How a rim pinch loses score with its distance from the object's middle, as ``balance`` does at
45 mm for a pinch through the middle. A guess: what hangs from one wall tips in the hand, and how
wide an object the pads still keep was not measured."""


class Output(TypedDict):
    route: str
    grasp_point: dict
    close_heading_deg: float
    tilt_deg: float
    preshape: float
    carry_tilt_deg: float
    cradle_deg: float
    hover_pose: dict
    centre_pose: dict
    centre_opening: float
    lift_pose: dict
    carry_pose: dict
    release_pose: dict
    score: float
    width_m: float
    failed_leg: str
    candidates_json: str
    reason: str


def _xyz(rows):
    rows = json.loads(rows) if isinstance(rows, str) else rows
    values = [[r["x"], r["y"], r["z"]] if isinstance(r, dict) else r for r in rows or []]
    found = np.asarray(values, dtype=float).reshape(-1, 3)
    return found[np.isfinite(found).all(axis=1)]


def _turn(angle, period=360.0):
    return (angle + period / 2) % period - period / 2


def _bell(x, width):
    return math.exp(-0.5 * (x / width) ** 2)


def _spans(points, heading_deg):
    """Middle and width of the outline along four horizontal directions, 45 degrees apart."""
    found = []
    for k in range(4):
        a = math.radians(heading_deg + 45 * k)
        low, high = np.percentile(points[:, :2] @ [math.cos(a), math.sin(a)], (1, 99))
        found.append(((low + high) / 2, high - low))
    return found


def long_axis(points):
    """The outline's longer horizontal axis: heading in degrees, half length, half breadth.

    Measured here because a box around a nearly round object may carry no heading.
    """
    best = None
    for yaw in range(0, 90, 3):
        a = math.radians(yaw)
        turned = points[:, :2] @ np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        low, high = np.percentile(turned, 2, axis=0), np.percentile(turned, 98, axis=0)
        x, y = (high - low) / 2
        if best is None or x * y < best[0]:
            best = (x * y, float(yaw), float(x), float(y))
    _, yaw, x, y = best
    return (yaw, x, y) if x >= y else (yaw + 90.0, y, x)


def section(points, x, y, heading_deg, band=BAND_M):
    """The object between two fingers closing along ``heading_deg`` through (x, y).

    Returns the middle of the section along the closing axis relative to (x, y), its width,
    and how far each side's outline is from square to the closing axis in degrees. None when
    the band holds too few points to measure.
    """
    c, s = math.cos(math.radians(heading_deg)), math.sin(math.radians(heading_deg))
    dx, dy = points[:, 0] - x, points[:, 1] - y
    along, across = dx * c + dy * s, dy * c - dx * s
    inside = np.abs(across) <= band
    if inside.sum() < 6:
        return None
    a, t = along[inside], across[inside]
    low, high = np.percentile(a, 3), np.percentile(a, 97)
    slopes = []
    for sign in (-1.0, 1.0):
        edges = []
        for start in np.linspace(-band, band, 5)[:-1]:
            cell = (t >= start) & (t < start + band / 2)
            if cell.sum() >= 3:
                edges.append((start + band / 4, np.percentile(sign * a[cell], 95)))
        if len(edges) < 3:
            slopes.append(0.0)
            continue
        u, v = np.asarray(edges).T
        slopes.append(abs(math.degrees(math.atan(np.polyfit(u, v, 1)[0]))))
    return (low + high) / 2, high - low, max(slopes)


def blocked(obstacles, x, y, z, heading_deg, width, opening):
    """Obstacle points inside the space both fingers sweep coming down open and closing to ``width``."""
    if not len(obstacles):
        return 0
    c, s = math.cos(math.radians(heading_deg)), math.sin(math.radians(heading_deg))
    dx, dy = obstacles[:, 0] - x, obstacles[:, 1] - y
    along, across = np.abs(dx * c + dy * s), np.abs(dy * c - dx * s)
    height = obstacles[:, 2] - z
    hit = np.zeros(len(obstacles), dtype=bool)
    for low, _, recess, outer, half in FINGER:
        # A finger that comes down to this level passed everything above it too.
        hit |= (
            (height > low)
            & (across < half + CLEAR_M)
            & (along > width / 2 + recess)
            & (along < opening / 2 + outer + CLEAR_M)
        )
    hit |= (height > PALM_M) & (along < 0.051 + CLEAR_M) & (across < 0.034 + CLEAR_M)
    return int(hit.sum())


def local(obj, x, y, heading_deg, width):
    """Lowest and highest level of the object where a pinch would close on it.

    Its underside is hidden from above. What stands on the support reaches down to it. Otherwise,
    and where a long object leans, the section is taken to be as deep as it is wide.
    """
    c, s = math.cos(math.radians(heading_deg)), math.sin(math.radians(heading_deg))
    dx, dy = obj["points"][:, 0] - x, obj["points"][:, 1] - y
    inside = np.abs(dy * c - dx * s) <= BAND_M
    heights = obj["points"][inside, 2]
    top = float(np.percentile(heights, 97))
    if obj["stands"] and top > obj["top_z"] - 0.5 * width:
        return obj["low_z"], top
    return max(obj["support_z"], min(float(np.percentile(heights, 3)), top - width)), top


def judge(obj, x, y, z, heading_deg, stroke, obstacles, offset=0.0):
    """Score one pinch centred ``offset`` off the middle of the section at (x, y), or say why not.

    ``z`` is a tool height, or None to get every height worth trying there.
    """
    cut = section(obj["points"], x, y, heading_deg)
    if cut is None:
        return [], "no surface between the fingers"
    middle, width, slope = cut
    c, s = math.cos(math.radians(heading_deg)), math.sin(math.radians(heading_deg))
    px, py = x + (middle + offset) * c, y + (middle + offset) * s
    if (stroke - width) / 2 - abs(offset) <= 0:
        return [], f"{1000 * width:.0f} mm across does not fit a {1000 * stroke:.0f} mm stroke"
    low, top = local(obj, x, y, heading_deg, width)
    lever = math.hypot(px - obj["mass"][0], py - obj["mass"][1])
    # How far the surface goes on to either side along the pads, in case the hand is off that way.
    dx, dy = obj["points"][:, 0] - px, obj["points"][:, 1] - py
    side = (dy * c - dx * s)[np.abs(dx * c + dy * s) < width / 2]
    ends = (np.percentile(side, 98), -np.percentile(side, 2)) if len(side) else (0.0, 0.0)
    aside = (py - obj["mass"][1]) * c - (px - obj["mass"][0]) * s
    ox, oy = obj["out"]
    toward = (ox * c + oy * s, oy * c - ox * s)
    shared = {
        # A pinch away from the centre of mass lets the object swing.
        "balance": _bell(lever, 0.045),
        # Flat pads hold a face square to the closing axis; on a slope they slide.
        "square": _bell(max(0.0, slope - 8.0), 14.0),
        # A section much narrower than the object is an end, or half hidden behind a neighbour.
        "whole": min(1.0, width / (1.4 * obj["breadth"])),
    }
    found, why = [], ""
    for level in heights(obj, low, top, width) if z is None else (z,):
        if obj["highest"](px, py) > level + PALM_M:
            why = "the object would reach the hand's body"
            continue
        opening = next(
            (
                o
                for o in (stroke, min(stroke, width + 0.030), min(stroke, width + 0.018))
                if not blocked(obstacles, px, py, level, heading_deg, width, o)
            ),
            None,
        )
        if opening is None:
            why = "a neighbour is where a finger has to go"
            continue
        grip = min(top, level + PAD[1]) - max(low, level + PAD[0])
        if grip <= 0.001:
            why = "the pads would close above the object"
            continue
        fit, catch, shift = _aimed(
            (opening - width) / 2 - abs(offset),
            _window(obj, (low + top) / 2 - level, aside, ends, _round(low, top, width)),
            toward,
            obj["off_m"],
        )
        if catch < 0.05:
            why = "the pads would only meet its side, which slides out of them"
            continue
        hold = _hold(level, low, top, width)
        if obj["high"]:
            # Room for the fingers is short there. Count from how many places the hand may really be
            # at they come down free.
            room = sum(
                not blocked(obstacles, px + d * ox, py + d * oy, level, heading_deg, width, opening)
                for d in (shift - share * obj["off_m"] for share in (0.0, 0.25, 0.5, 0.75, 1.0))
            )
            hold = float(np.interp(top - level, *zip(*HELD_UNDER_TOP, strict=True))) * max(
                0.1, room / 5
            )
        factors = {
            # Both fingers have to come down beside the object, also with the hand off that way.
            "fit": fit,
            "hold": hold,
            "pads": min(1.0, 0.35 + grip / 0.012),
            "catch": catch,
            **shared,
        }
        found.append(
            {
                "grasp_point": {
                    "x": float(px + shift * ox),
                    "y": float(py + shift * oy),
                    "z": float(level),
                },
                "close_heading_deg": float(_turn(heading_deg)),
                "tilt_deg": 0.0,
                "preshape": float(min(1.0, opening / stroke)),
                "score": float(math.prod(factors.values())),
                "width_m": float(width),
                "belly_m": float((low + top) / 2 - level),
                "aimed_out_m": float(shift),
                "factors": {k: round(float(v), 3) for k, v in factors.items()},
            }
        )
    return found, why


def _below(margin):
    """The chance that the hand is off by less than ``margin`` to one side."""
    return 0.5 + 0.5 * math.erf(margin / (AIM_M * math.sqrt(2)))


def _window(obj, up, aside, ends, round_section=False):
    """How far the hand may stand off along the pads, to one side and to the other, and still hold.

    ``ends`` is how far the surface goes on to either side, ``aside`` how far the pinch is from the
    middle and ``up`` how far the widest level is above the tool. A curved outline touches flat pads
    along one line. Near a pad's edge that line rolls off it and the object is pressed out.
    """
    if not obj["compact"]:
        return tuple(end + FINGER[0][4] - 0.002 for end in ends)
    half = next((row[4] for row in FINGER if up < row[1]), FINGER[-1][4]) - PAD_EDGE_M
    half = min(half, ROLLS_M) if round_section else half
    return half - aside, half + aside


def _aimed(margin, window, toward, off_m):
    """(fit, catch, shift): the chances that the object ends between the jaws and on the pads.

    Open jaws forgive ``margin`` along the closing axis, the pads only ``window`` across it. The hand
    may stand up to ``off_m`` nearer to the arm's base than it reports. ``toward`` splits the outward
    direction between the two axes, so a heading that lets the jaws take up the offset scores higher.
    ``shift`` is how far outward to aim, to have what is left of it on both sides of the window.
    """
    best = None
    for shift in (0.0, off_m / 4, off_m / 2):
        fit = catch = 0.0
        for share in (0.0, 0.25, 0.5, 0.75, 1.0):
            along, across = ((shift - share * off_m) * k for k in toward)
            fit += 0.2 * max(0.0, _below(margin - along) + _below(margin + along) - 1)
            catch += 0.2 * max(0.0, _below(window[0] - across) + _below(window[1] + across) - 1)
        if best is None or fit * catch > best[0] * best[1] + 0.02:
            best = (fit, catch, shift)
    return best


def _round(low, top, width):
    """Whether a section may be round: about as deep as it is wide. A ring is flatter, a pen is taller."""
    return 0.55 * width < top - low < 1.6 * width


def _hold(z, low, top, width):
    """How well the pinch keeps the object while it hangs in the hand."""
    widest = (low + top) / 2
    if _round(low, top, width):
        return float(np.interp(widest - z, *zip(*HELD, strict=True)))
    # Upright sides have no widest level: the pads go to the middle, or as near as the height allows.
    return _bell(max(0.0, abs(z + (PAD[0] + PAD[1]) / 2 - widest) - 0.006), 0.012)


def describe(points, obb, support_z):
    """What the ranker needs of the object from its points and box."""
    heading, length, breadth = long_axis(points)
    centre = obb["center"]
    top, seen = (float(np.percentile(points[:, 2], q)) for q in (98, 2))
    if support_z is None:
        support_z = min(seen, float(centre["z"]) - float(obb["extent"]["z"]))
    # From above, a standing object hides its lower half. One as tall as it is wide, or whose side
    # is seen down to the support, stands on it. Otherwise something holds it up: take it as round.
    stands = top - support_z < 2.6 * 2 * breadth or seen < support_z + 0.02
    low = support_z if stands else max(support_z, top - 2 * breadth)
    spans = _spans(points, heading)
    # Not clearly long: an apple, a ring, a cup. The apple of the captured scene is 1.26 to 1.
    compact = max(w for _, w in spans) < 1.6 * min(w for _, w in spans)
    middle = points[:, :2].mean(axis=0)
    if compact:
        # The cameras see more of one side, which pulls the mean of the points there.
        a = math.radians(heading)
        x, y = spans[0][0], spans[2][0]
        middle = (x * math.cos(a) - y * math.sin(a), x * math.sin(a) + y * math.cos(a))
    return {
        "points": points,
        "heading": heading,
        "length": length,
        "breadth": breadth,
        "elongated": length > 1.15 * breadth,
        "centre": (float(centre["x"]), float(centre["y"]), (low + top) / 2),
        "compact": bool(compact),
        "mass": (float(middle[0]), float(middle[1])),
        "top_z": top,
        "low_z": float(low),
        "support_z": float(support_z),
        "stands": bool(stands),
        "out": (0.0, 0.0),
        "off_m": 0.0,
        "high": False,
        "highest": lambda x, y: float(
            np.max(
                points[np.hypot(points[:, 0] - x, points[:, 1] - y) < 0.045, 2], initial=float(low)
            )
        ),
    }


def heights(obj, low, top, width):
    """Tool heights worth trying on a section that reaches from ``low`` to ``top``.

    With ``obj["high"]`` those above the usual ones, on what stands upright and is tall for its width.
    """
    floor = obj["support_z"] + LOWEST_M
    if _round(low, top, width):
        below = (0.040, 0.032, 0.025, 0.018, 0.010)
        tried = [floor, floor + 0.004, *((low + top) / 2 - d for d in below)] * (not obj["high"])
    else:
        ideal = (low + top) / 2 - (PAD[0] + PAD[1]) / 2
        tried = [ideal + d for d in (0.0, -0.006, 0.006, -0.012, 0.012)]
        if obj["high"]:
            under = top - HELD_UNDER_TOP[-1][0]
            tried = [(tried[-1] + under) / 2, under] if top - low > 3 * width else []
    floor = max(floor, top - PALM_M + 0.002)
    return sorted({round(min(max(z, floor), max(floor, top - 0.006)), 4) for z in tried})


def propose(obj, stroke, obstacles):
    """All pinches that fit, over closing headings, stations along the object and heights."""
    ox, oy = obj["mass"]
    reach = np.hypot(obj["points"][:, 0] - ox, obj["points"][:, 1] - oy).max()
    found, refused = [], {}
    for k in range(18):
        heading = obj["heading"] + 90 + 10 * k
        c, s = math.cos(math.radians(heading)), math.sin(math.radians(heading))
        for step in range(-6, 7):
            t = 0.012 * step
            if abs(t) > reach:
                continue
            grasps, why = judge(obj, ox - t * s, oy + t * c, None, heading, stroke, obstacles)
            found += grasps
            if why and not grasps:
                refused[why] = refused.get(why, 0) + 1
    if obj.get("rims"):
        grasps, missed = walls(obj, stroke, obstacles)
        found += grasps
        for why, count in missed.items():
            refused[why] = refused.get(why, 0) + count
    return found, refused


def hollow(obj):
    """How far under the object's top its middle lies, as far as that is seen from above.

    A bowl or a cup shows its floor there, a ring or a deep cup nothing at all.
    """
    points = obj["points"]
    off = np.hypot(points[:, 0] - obj["mass"][0], points[:, 1] - obj["mass"][1])
    near = off < 0.4 * obj["breadth"]
    if near.sum() < 6:
        return obj["top_z"] - obj["low_z"]
    return obj["top_z"] - float(np.percentile(points[near, 2], 90))


def walls(obj, stroke, obstacles):
    """Pinches across the wall of a hollow object, one finger inside it and one outside.

    Every closing line through the object's middle crosses the rim twice, and both crossings are
    candidates. The tool goes 12 mm under the rim, so the tip pad and its shoulder close on the wall.
    """
    if hollow(obj) < RIM_DEEP_M:
        return [], {}
    (ox, oy), top = obj["mass"], obj["top_z"]
    upper = obj["points"][obj["points"][:, 2] > top - RIM_M]
    level = max(top - 0.012, obj["support_z"] + LOWEST_M)
    grip = min(top, level + PAD[1]) - (level + PAD[0])
    found, refused = [], {}

    def no(why):
        refused[why] = refused.get(why, 0) + 1

    for k in range(18):
        heading = obj["heading"] + 10 * k
        c, s = math.cos(math.radians(heading)), math.sin(math.radians(heading))
        dx, dy = upper[:, 0] - ox, upper[:, 1] - oy
        along, across = dx * c + dy * s, dy * c - dx * s
        band = np.abs(across) <= BAND_M
        for sign in (1.0, -1.0):
            wall, far = sign * along[band & (sign * along > 0)], -sign * along[band & (sign * along < 0)]
            if len(wall) < 6:
                no("no rim is seen there")
                continue
            inner, outer = (float(np.percentile(wall, q)) for q in (3, 97))
            # A flat pad meets the inside of a round wall with its two edges, not with its middle.
            width = outer - inner + FINGER[1][4] ** 2 / (2 * max(inner, FINGER[1][4]))
            if width > RIM_WALL_M:
                no(f"the wall is more than {1000 * RIM_WALL_M:.0f} mm across")
                continue
            # From this wall's inner face to the one opposite, which is as far again when it is hidden.
            room = inner + (float(np.percentile(far, 3)) if len(far) >= 6 else inner)
            px, py = ox + sign * (inner + outer) / 2 * c, oy + sign * (inner + outer) / 2 * s
            fits = [
                o
                for o in (stroke, min(stroke, width + 0.030), min(stroke, width + 0.018))
                if (o - width) / 2 + FINGER[1][3] + CLEAR_M <= room
            ]
            if not fits:
                no("a finger has no room inside it")
                continue
            opening = next(
                (o for o in fits if not blocked(obstacles, px, py, level, heading, width, o)), None
            )
            if opening is None:
                no("a neighbour is where a finger has to go")
                continue
            margin = (opening - width) / 2
            ax, ay = upper[:, 0] - px, upper[:, 1] - py
            side = (ay * c - ax * s)[np.abs(ax * c + ay * s) < width / 2 + margin]
            # The wall bends away from the pads. It counts as far as it stays between the open jaws.
            window = tuple(
                float(end) + FINGER[0][4] - 0.002
                for end in (np.percentile(side, 98), -np.percentile(side, 2))
            )
            out = obj["out"]
            toward = (out[0] * c + out[1] * s, out[1] * c - out[0] * s)
            fit, catch, shift = _aimed(margin, window, toward, obj["off_m"])
            if catch < 0.05:
                no("the pads would only meet the wall's bend, which slides out of them")
                continue
            factors = {
                "fit": fit,
                "catch": catch,
                "pads": min(1.0, 0.35 + grip / 0.012),
                # Held by one wall the object hangs to one side of the hand.
                "hangs": _bell(math.hypot(px - ox, py - oy), RIM_SWING_M),
            }
            found.append(
                {
                    "grasp_point": {
                        "x": float(px + shift * out[0]),
                        "y": float(py + shift * out[1]),
                        "z": float(level),
                    },
                    "close_heading_deg": float(_turn(heading)),
                    "tilt_deg": 0.0,
                    "preshape": float(min(1.0, opening / stroke)),
                    "score": float(math.prod(factors.values())),
                    "width_m": float(width),
                    "belly_m": 0.0,
                    "aimed_out_m": float(shift),
                    "factors": {k: round(float(v), 3) for k, v in factors.items()},
                    "kind": "rim",
                }
            )
    return found, refused


def relative(obj, grasp, bearing):
    """The grasp as a prior stores it: station along the long axis, height from the box centre, heading."""
    axis = obj["heading"] if obj["elongated"] else bearing
    a = math.radians(axis)
    dx = grasp["grasp_point"]["x"] - obj["centre"][0]
    dy = grasp["grasp_point"]["y"] - obj["centre"][1]
    return (
        dx * math.cos(a) + dy * math.sin(a),
        grasp["grasp_point"]["z"] - obj["centre"][2],
        _turn(grasp["close_heading_deg"] - axis, 180.0),
    )


def recall(obj, prior, stroke, obstacles, bearing):
    """The prior's grasps, placed on the object as it lies now."""
    axis = obj["heading"] if obj["elongated"] else bearing
    a = math.radians(axis)
    found = []
    for row in prior:
        if row["successes"] * 2 < row["trials"]:
            continue
        off = row["offset_m"]
        for along in {off["x"], -off["x"]}:
            x = obj["centre"][0] + along * math.cos(a)
            y = obj["centre"][1] + along * math.sin(a)
            z = max(obj["centre"][2] + off["z"], obj["support_z"] + LOWEST_M)
            heading = axis + row["heading_from_long_axis_deg"]
            grasps, _ = judge(obj, x, y, z, heading, stroke, obstacles, off.get("y", 0.0))
            found += [{**grasp, "from_prior": True} for grasp in grasps]
    return found


def weigh(obj, grasps, prior, history, bearing):
    """Blend each geometric score with trials of similar grasps, offline and in this run."""
    rows = [
        (
            abs(r["offset_m"]["x"]),
            r["offset_m"]["z"],
            r["heading_from_long_axis_deg"],
            r["trials"],
            r["successes"],
        )
        for r in prior
    ]
    for grasp in grasps:
        along, height, turn = relative(obj, grasp, bearing)
        wins, count = TRIALS * grasp["score"], TRIALS
        for px, pz, ph, n, k in rows:
            near = _bell(abs(along) - px, 0.010) * _bell(height - pz, 0.005)
            near *= _bell(_turn(turn - ph, 180.0), 12.0)
            wins, count = wins + near * k, count + near * n
        for h in history:
            near = _alike(obj, grasp, h)
            # One failure here outweighs a few offline successes; a hold is remembered the same way.
            count += near * 12
            wins += near * 12 * (h["outcome"] in KEPT)
        grasp["score"] = float(wins / count)


def _alike(obj, grasp, tried):
    """How much an earlier attempt says about this grasp, 0 to 1.

    A close on nothing says the hand is not where it reports, or came down too high. That speaks
    against everything near it as high or higher at a similar heading. Turned by 90 degrees, the
    offset the pads missed by falls along the closing axis, where open jaws forgive it. The same
    helps a round object that slipped, since closing on it has centred it that way.
    """
    p, q = grasp["grasp_point"], tried["grasp_point"]
    empty = tried["outcome"] == "empty"
    turned = empty or obj["compact"]
    near = _bell(math.dist((p["x"], p["y"]), (q["x"], q["y"])), 0.025 if empty else 0.008)
    turn = _turn(grasp["close_heading_deg"] - tried["close_heading_deg"], 180.0)
    near *= _bell(turn, 35.0 if turned else 20.0)
    lower = max(0.0, q["z"] - p["z"]) if tried["outcome"] not in KEPT else p["z"] - q["z"]
    return near * _bell(lower, 0.008 if empty else 0.005)


def _same(a, b):
    p, q = a["grasp_point"], b["grasp_point"]
    return (
        math.dist((p["x"], p["y"]), (q["x"], q["y"])) < 0.010
        and abs(p["z"] - q["z"]) < 0.003
        and abs(_turn(a["close_heading_deg"] - b["close_heading_deg"], 180.0)) < 15
    )


def _aside(grasp, history):
    """Where to move over when similar pinches closed on nothing: along the pads one way and the
    other, then along the closing axis. The same offset would miss at the same place again."""
    count = sum(
        h["outcome"] == "empty"
        and math.dist(*[(g["grasp_point"]["x"], g["grasp_point"]["y"]) for g in (grasp, h)]) < 0.03
        and abs(_turn(grasp["close_heading_deg"] - h["close_heading_deg"], 180.0)) < 45
        for h in history
    )
    along, across = ((0, 0), (0, 1), (0, -1), (1, 0), (-1, 0))[count % 5]
    a = math.radians(grasp["close_heading_deg"])
    return STEP_M * np.array(
        [
            along * math.cos(a) - across * math.sin(a),
            along * math.sin(a) + across * math.cos(a),
            0.0,
        ]
    )


def _shift(history, centre):
    """How far the hand has been landing from where it was sent, near this object, as a correction."""
    off = [
        [h["grasp_point"][k] - h["hand_point"][k] for k in "xyz"]
        for h in history
        if h.get("hand_point")
        and math.dist((h["grasp_point"]["x"], h["grasp_point"]["y"]), centre[:2]) < 0.12
    ]
    if not off:
        return np.zeros(3)
    return np.clip(np.mean(off, axis=0), -0.02, 0.02)


def _times(a, b):
    """The rotation ``b`` followed by ``a``, as w, x, y, z quaternions."""
    v, w = np.array(a[1:]), np.array(b[1:])
    turned = a[0] * w + b[0] * v + np.cross(v, w)
    return np.array([a[0] * b[0] - v @ w, *turned])


def _about(axis, degrees):
    half = math.radians(degrees) / 2
    return np.array([math.cos(half), *(math.sin(half) * np.asarray(axis, dtype=float))])


def _apply(q, v):
    return _times(_times(q, np.array([0.0, *v])), q * (1, -1, -1, -1))[1:]


def held_pose(obj, point, heading, rotation, turn, height, goal=None):
    """The pose of a hand that closed on the object at ``point`` with ``rotation`` and then made ``turn``.

    ``height`` is where the tool of a hand kept vertical would be. The lowest of fingers and object
    ends as high as it would there. With ``goal`` the object's middle, not the hand, is over it.
    """
    a = math.radians(heading)
    hand = np.array([point[k] for k in "xyz"])
    middle = np.array([*obj["mass"], (obj["low_z"] + obj["top_z"]) / 2]) - hand
    seen = obj["points"] - hand
    # The underside is hidden from above. Take the object as the same on both sides of its middle.
    body = np.vstack([seen, 2 * middle - seen])
    fingers = [
        (
            side * (HALF_STROKE_M + outer) * math.cos(a),
            side * (HALF_STROKE_M + outer) * math.sin(a),
            low,
        )
        for low, _, _, outer, _ in FINGER
        for side in (-1, 1)
    ]
    lowest = min(
        min(_apply(turn, v)[2] for v in fingers),
        float(np.percentile([_apply(turn, v)[2] for v in body], 2)),
    )
    upright = min(PAD[0], obj["low_z"] - hand[2])
    at = hand[:2] if goal is None else np.array([goal["x"], goal["y"]]) - _apply(turn, middle)[:2]
    q = _times(turn, [rotation[k] for k in "wxyz"])
    return {
        "position": {"x": float(at[0]), "y": float(at[1]), "z": float(height + upright - lowest)},
        "rotation": dict(zip("wxyz", map(float, q), strict=True)),
    }


def route(
    frame,
    obj,
    point,
    heading,
    pitch,
    hover_z,
    lift_z,
    carry_point,
    base,
    tilt=0.0,
    lean=0.0,
    tips=10.0,
    rise=0.0,
    aimed_out=0.0,
):
    """Hover, pick, lift, carry and release poses of one grasp.

    ``pitch`` turns the hand about the horizontal axis across its closing axis while it lifts,
    fingertips towards ``heading`` when positive, so that one finger comes to lie under the object.
    On the way to ``carry_point`` the hand swings with the arm's base. ``tilt`` is the pick's lean
    about the closing axis. ``rise`` and ``lean`` are how far the fingertips point away from the
    arm's base after the lift and at the goal, which makes a hand reach further. ``tips`` is how far
    they point towards it in the hover pose. ``aimed_out`` is how far outward of the section's middle
    ``point`` is. Closing takes that out along the closing axis.
    """
    a = math.radians(heading)
    rotation = frame(heading, tilt)["rotation"]

    def tipped(at, degrees):
        """The turn that points the fingertips away from the arm's base, seen from there."""
        if not base:
            return _about((math.cos(a), math.sin(a), 0.0), degrees)
        b = math.atan2(at["y"] - base["y"], at["x"] - base["x"])
        return _about((math.sin(b), -math.cos(b), 0.0), degrees)

    q = _times(tipped(point, -tips), [rotation[k] for k in "wxyz"]) if base else None
    poses = [
        {
            "position": {**point, "z": hover_z},
            "rotation": dict(zip("wxyz", map(float, q), strict=True)) if base else rotation,
        },
        {"position": {**point}, "rotation": rotation},
    ]
    across, along = (math.sin(a), -math.cos(a), 0.0), (math.cos(a), math.sin(a), 0.0)
    straight = _times(_about(across, pitch), _about(along, -tilt))
    poses.append(
        held_pose(obj, point, heading, rotation, _times(tipped(point, rise), straight), lift_z)
    )
    if carry_point:
        swing = 0.0
        if base:
            to = [math.atan2(p["y"] - base["y"], p["x"] - base["x"]) for p in (point, carry_point)]
            swing = _turn(math.degrees(to[1] - to[0]))
        out = obj["out"]
        gone = aimed_out * (out[0] * along[0] + out[1] * along[1])
        held = {**point, "x": point["x"] - gone * along[0], "y": point["y"] - gone * along[1]}
        for angle in (pitch, math.copysign(min(abs(pitch), RELEASE_DEG), pitch)):
            turn = _times(_about((0, 0, 1), swing), _about(across, angle))
            turn = _times(tipped(carry_point, lean), _times(turn, _about(along, -tilt)))
            poses.append(
                held_pose(obj, held, heading, rotation, turn, carry_point["z"], carry_point)
            )
    return poses


def further(poses, base, spare):
    """The same poses ``spare`` further away from the arm's base."""
    if not base or not spare:
        return poses
    moved = []
    for pose in poses:
        at = pose["position"]
        dx, dy = at["x"] - base["x"], at["y"] - base["y"]
        k = 1 + spare / max(math.hypot(dx, dy), spare)
        moved.append({**pose, "position": {**at, "x": base["x"] + k * dx, "y": base["y"] + k * dy}})
    return moved


def centre(frame, obj, grasp, point, heading, hover_z, base, tips, obstacles, stroke):
    """Hover and pinch poses a quarter turn off, and how far to close there to centre the object.

    Only for an object that the pads would press out when they are a few millimetres off along them.
    Along the closing axis the open jaws forgive that, so a squeeze there first takes it out.
    """
    if not obj["compact"] or grasp["factors"]["catch"] > 0.8 or grasp.get("kind") == "rim":
        return [], 0.0
    out = math.degrees(math.atan2(point["y"] - base["y"], point["x"] - base["x"])) if base else 0.0
    quarter = min((heading - 90, heading + 90), key=lambda h: abs(_turn(h - out + 60)))
    cut = section(obj["points"], point["x"], point["y"], quarter)
    if cut is None or cut[1] > stroke - 0.02:
        return [], 0.0
    if blocked(obstacles, *point.values(), quarter, cut[1], stroke):
        return [], 0.0
    poses = route(frame, obj, point, quarter, 0.0, hover_z, hover_z, None, base, tips=tips)[:2]
    return poses, max(0.0, (cut[1] - 0.004) / stroke)


def ways(heading, bearing):
    """(closing heading, pitch) of both hands that make one pinch, the pitch sending the tips outward.

    From where the arm's base stands, the wrist takes closing headings up to 20 degrees left of
    the bearing and 180 right of it, and pitches tips outward by 75 degrees near the bearing, 60
    further off it (measured on the captured twin's left arm).
    """
    found = []
    for h in (heading, heading + 180):
        off = _turn(h - bearing + 80) - 80
        tips = off if off > -100 else off + 180
        steep = 75.0 if -45 <= tips <= 50 else 60.0
        found.append(
            (abs(tips) + 30 * (off > 20), float(_turn(h)), steep if tips == off else -steep)
        )
    return [(h, pitch) for _, h, pitch in sorted(found)]


def upright(heading, bearing):
    """Both hands that make one pinch. First the one that leans outward about its closing axis."""
    return sorted(
        (float(_turn(heading)), float(_turn(heading + 180))),
        key=lambda h: abs(_turn(h - (bearing - 90))),
    )


def options(grasps, bearing, cradle_deg):
    """(grasp, closing heading, pitch, which way it leans outward) in the order the arm is asked."""

    def pitched(count, steepest):
        # A hand pitched over a wall would lay a finger on it.
        for grasp in (g for g in grasps[:count] if g.get("kind") != "rim"):
            for heading, pitch in ways(grasp["close_heading_deg"], bearing):
                for angle in sorted({min(steepest, abs(pitch)), min(steepest, 45.0)}, reverse=True):
                    yield grasp, heading, math.copysign(angle, pitch), 0

    if cradle_deg:
        yield from pitched(12, cradle_deg)
    for grasp in grasps[:24]:
        first, second = upright(grasp["close_heading_deg"], bearing)
        yield grasp, first, 0.0, 1
        yield grasp, second, 0.0, -1
    # Pitched, fingertips outward, the hand reaches further than it does upright.
    if not cradle_deg:
        yield from pitched(4, 60.0)


def outward(point, base):
    """The lean with which an upright hand reaches this far from its arm's shoulder, in degrees."""
    if not base:
        return 0.0
    far = math.hypot(point["x"] - base["x"], point["y"] - base["y"]) - REACH_M
    return min(5.0 * math.ceil(max(0.0, far) / 0.013), 25.0)


def seek(
    ctx,
    out,
    obj,
    prior,
    history,
    frame,
    base,
    bearing,
    stroke,
    obstacles,
    hover_z,
    lift_z,
    carry_point,
    max_queries,
    cradle_deg,
):
    """``out`` with the best pinch on ``obj`` that the arm can reach, or with why there is none, and
    how many path questions that took."""
    grasps, refused = propose(obj, stroke, obstacles)
    grasps += recall(obj, prior, stroke, obstacles, bearing)
    if not grasps:
        out["reason"] = "no pinch fits: " + "; ".join(
            f"{why} ({n})" for why, n in sorted(refused.items(), key=lambda r: -r[1])[:3]
        )
        return out, 0
    weigh(obj, grasps, prior, history, bearing)
    # Among equals first the hand that leans outward about its closing axis, which reaches furthest.
    grasps.sort(
        key=lambda g: (
            -round(g["score"], 2),
            abs(_turn(g["close_heading_deg"] - bearing + 90, 180)),
        )
    )
    ranked = []
    for grasp in grasps:
        if len(ranked) < 40 and not any(_same(grasp, kept) for kept in ranked):
            ranked.append(grasp)
    failed = [h for h in history if h["outcome"] not in KEPT]
    fresh = [g for g in ranked if _aside(g, history).any() or not any(_same(g, h) for h in failed)]
    shift = _shift(history, obj["centre"])
    listed = [{**g, "reachable": None} for g in fresh]
    out["candidates_json"] = json.dumps(listed[:20])
    if not fresh:
        out.update(route="exhausted", reason="every distinct pinch that fits was already tried")
        return out, 0

    queries, reason, furthest, approach = 0, "", -1, 0
    dead, choice, edge = set(), None, None
    for grasp, heading, pitch, side in options(listed, bearing, cradle_deg):
        at = grasp["grasp_point"]
        # What stops one pinch stops the same one a few millimetres higher.
        kind = (round(heading), pitch, round(at["x"], 2), round(at["y"], 2))
        if kind in dead:
            continue
        if queries >= max_queries:
            break
        moved = shift + _aside(grasp, history)
        point = {k: float(at[k] + d) for k, d in zip("xyz", moved, strict=True)}
        point["z"] = max(point["z"], obj["support_z"] + LOWEST_M)
        above = APPROACH_DEG if point["z"] < obj["support_z"] + LOW_M else (0.0, *APPROACH_DEG[1:3])
        tilt, rise = 0.0, 0.0 if pitch else outward(point, base)
        lean = 0.0 if pitch or not carry_point else outward(carry_point, base)
        most = {1: 30.0, 2: rise + 30, 3: lean + 30, 4: lean + 30}
        # Leaning about its closing axis takes a hand outward only if it closes across the way there.
        sideways = abs(_turn(heading - bearing + 90, 180)) < 45
        hovers = 1
        while queries < max_queries:
            tips = above[approach % len(above)]
            poses = route(
                frame,
                obj,
                point,
                heading,
                pitch,
                hover_z,
                lift_z,
                carry_point,
                base,
                side * tilt,
                lean,
                tips,
                rise,
                grasp["aimed_out_m"],
            )
            answer = ctx.tool("robot.check_motion_path", poses=poses)
            queries += 1
            if answer["reachable"]:
                choice = (grasp, point, heading, pitch, side * tilt, lean, tips, poses)
                if not base:
                    break
                answer = ctx.tool("robot.check_motion_path", poses=further(poses, base, SPARE_M))
                queries += 1
                if answer["reachable"]:
                    break
                edge, choice = edge or choice, None
            reason, leg = answer.get("reason") or "No reachable path.", answer.get("failed_index")
            furthest = max(furthest, -1 if leg is None else leg)
            # Each leg has its own remedy: another way to tip the hover, more lean for the others.
            if leg == 0 and hovers < len(above):
                approach, hovers = approach + 1, hovers + 1
            elif leg == 1 and not pitch and tilt < most[1] and sideways:
                tilt += 15
                rise, lean = max(rise, tilt), max(lean, tilt)
            elif leg == 2 and not pitch and rise < most[2]:
                rise += 15
            elif leg in (3, 4) and not pitch and lean < most[3]:
                lean += 15
            else:
                break
        grasp["reachable"] = answer["reachable"]
        if answer["reachable"]:
            break
        dead.add(kind)
    # Without anything that has room to spare, the best one at the edge of the reach.
    spare, choice = SPARE_M if choice else 0.0, choice or edge
    if choice:
        choice[0]["reachable"] = True
    out["candidates_json"] = json.dumps(listed[:20])
    if not choice:
        out["failed_leg"] = LEGS[furthest] if furthest >= 0 else ""
        out["reason"] = f"{queries} path queries, last: {reason}"
        return out, queries
    grasp, point, heading, pitch, tilt, lean, tips, poses = choice
    out.update(
        route="selected",
        grasp_point=point,
        close_heading_deg=float(heading),
        tilt_deg=tilt,
        preshape=grasp["preshape"],
        carry_tilt_deg=float(lean),
        cradle_deg=float(pitch),
        hover_pose=poses[0],
        lift_pose=poses[2],
        carry_pose=poses[3] if carry_point else {},
        release_pose=poses[4] if carry_point else {},
        score=round(grasp["score"], 4),
        width_m=grasp["width_m"],
    )
    first, squeeze = [], 0.0
    if tilt == 0 and grasp["preshape"] == 1.0:
        first, squeeze = centre(
            frame, obj, grasp, point, heading, hover_z, base, tips, obstacles, stroke
        )
    if first:
        path = further([*first, *poses[1:]], base, spare)
        if ctx.tool("robot.check_motion_path", poses=path)["reachable"]:
            out.update(hover_pose=first[0], centre_pose=first[1], centre_opening=float(squeeze))
    return out, queries


def run(
    ctx: NodeContext,
    points_json: str,
    target_obb: dict,
    hover_z: float,
    lift_z: float,
    obstacles_json: str = "[]",
    support_z: float | None = None,
    prior_json: str = "{}",
    history_json: str = "[]",
    carry_point: dict | None = None,
    max_queries: int = 40,
    cradle_deg: float = 0.0,
    hand_off_m: float = HAND_OFF_M,
    rim_pinches: bool = False,
) -> Output:
    """Generate, score and order pinches, then ask the arm for the first one it can reach.

    ``carry_point`` is where the object goes, at the height a hand kept vertical would carry it.
    With it the choice also has to reach there. ``cradle_deg`` pitches the hand while it lifts, so
    that the lower finger comes under the object. At 0 it stays vertical where the arm allows.
    ``hand_off_m`` is how far the hand may stand nearer to the arm's base than the arm reports. It is
    0 for a caller that measures and corrects this itself. ``rim_pinches`` adds pinches across the
    wall of a hollow object, one finger inside, to those through its middle.
    """
    out: Output = {
        "route": "none_reachable",
        "grasp_point": {},
        "close_heading_deg": 0.0,
        "tilt_deg": 0.0,
        "preshape": 1.0,
        "carry_tilt_deg": 0.0,
        "cradle_deg": 0.0,
        "hover_pose": {},
        "centre_pose": {},
        "centre_opening": 0.0,
        "lift_pose": {},
        "carry_pose": {},
        "release_pose": {},
        "score": 0.0,
        "width_m": 0.0,
        "failed_leg": "",
        "candidates_json": "[]",
        "reason": "",
    }
    points = _xyz(points_json)
    if len(points) < 12:
        out["reason"] = f"{len(points)} surface points are too few to measure a pinch"
        return out
    obj = describe(points, target_obb, support_z)
    obj["rims"] = bool(rim_pinches)
    obstacles = _xyz(obstacles_json)
    prior = (json.loads(prior_json or "{}") or {}).get("grasps") or []
    history = json.loads(history_json or "[]") or []
    frames = {}

    def frame(heading, tilt):
        key = (round(heading, 3), tilt)
        if key not in frames:
            frames[key] = ctx.tool("robot.grasp_frame", close_heading_deg=heading, tilt_deg=tilt)
        return frames[key]

    first = frame(_turn(obj["heading"] + 90), 0.0)
    stroke = float(first["stroke"])
    base = first.get("shoulder")
    bearing = (
        math.degrees(math.atan2(obj["centre"][1] - base["y"], obj["centre"][0] - base["x"]))
        if base
        else obj["heading"]
    )
    if base:
        a = math.radians(bearing)
        obj.update(out=(math.cos(a), math.sin(a)), off_m=float(hand_off_m))
    rest = (history, frame, base, bearing, stroke, obstacles, hover_z, lift_z, carry_point)
    found, queries = seek(ctx, {**out}, obj, prior, *rest, max_queries, cradle_deg)
    if found["route"] != "selected" and obj["top_z"] - obj["low_z"] > 3 * 2 * obj["breadth"]:
        # Beside a bowl there may be room for the fingers only above its rim.
        left = max(max_queries - queries, max_queries // 3)
        higher, _ = seek(ctx, {**out}, {**obj, "high": True}, [], *rest, left, cradle_deg)
        if higher["route"] == "selected":
            return higher
    return found
