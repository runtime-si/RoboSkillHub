"""Targets and containers measured from two ray-cast RGB-D views of a synthetic table."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).parents[1] / "skills/locating-tabletop-targets/scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


see = _load("locate_target")
derive = _load("derive_appearance").derive

RED, BLUE, YELLOW, WHITE = (190, 30, 35), (30, 60, 190), (225, 190, 30), (225, 225, 220)
BROWN, GREY = (120, 80, 50), (150, 150, 150)
BOWL = (0.10, 0.05)
RADIUS, RIM = 0.09, 0.08
CORNERS = np.array([[-0.35, -0.25], [0.35, 0.25]])


def ball(x, y, z, color=RED, r=0.036):
    return color, lambda p: np.linalg.norm(p - [x, y, z], axis=-1) - r


def rod(a, b, color, r=0.008):
    a, b = np.array(a, float), np.array(b, float)

    def far(p):
        t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        return np.linalg.norm(p - a - t[..., None] * (b - a), axis=-1) - r

    return color, far


def bowl(x, y, color=BROWN):
    def drum(p, r, low, high):
        d = np.stack(
            [np.hypot(p[..., 0] - x, p[..., 1] - y) - r, low - p[..., 2], p[..., 2] - high]
        )
        return np.linalg.norm(np.maximum(d, 0), axis=0) + np.minimum(d.max(0), 0)

    return color, lambda p: np.maximum(
        drum(p, RADIUS, 0, RIM), -drum(p, RADIUS - 0.005, 0.008, RIM + 0.05)
    )


def slab(p):
    low, high = CORNERS
    d = np.stack(
        [
            low[0] - p[..., 0],
            p[..., 0] - high[0],
            low[1] - p[..., 1],
            p[..., 1] - high[1],
            p[..., 2],
        ]
    )
    return np.linalg.norm(np.maximum(d, 0), axis=0) + np.minimum(d.max(0), 0)


def camera(name, at, lean, things, size=(280, 220), focal=270.0):
    """Sphere-trace one camera that looks down and leans about the world's x axis."""
    w, h = size
    c, s = np.cos(np.pi - lean), np.sin(np.pi - lean)
    rot = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    k = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1.0]])
    v, u = np.indices((h, w))
    rays = np.stack([(u - w / 2) / focal, (v - h / 2) / focal, np.ones((h, w))], -1) @ rot.T
    long = np.linalg.norm(rays, axis=-1)
    depth = np.zeros((h, w))
    for _ in range(90):
        points = np.array(at) + rays * depth[..., None]
        depth += np.min([far(points) for _, far in things], axis=0) / long
        depth = np.minimum(depth, 3.0)
    points = np.array(at) + rays * depth[..., None]
    nearest = np.argmin([far(points) for _, far in things], axis=0)
    rng = np.random.default_rng(0)
    rgb = np.array([color for color, _ in things])[nearest] * rng.uniform(0.92, 1.0, (h, w, 1))
    half = (np.pi - lean) / 2
    rotation = {"w": float(np.cos(half)), "x": float(np.sin(half)), "y": 0.0, "z": 0.0}
    return {
        "name": name,
        "rgb": rgb.astype(np.uint8),
        "depth": np.where(depth < 2.9, depth, 0.0),
        "intrinsics": k.tolist(),
        "pose": {"position": dict(zip("xyz", at, strict=True)), "rotation": rotation},
    }


def scene(*things):
    things = [(GREY, slab), *things]
    return {
        "cameras": [
            camera("top", (0.0, -0.35, 0.7), 0.45, things),
            camera("overhead_plane", (0.0, 0.0, 0.8), 0.0, things),
        ]
    }


APPLE = {
    "name": "apple",
    "kind": "object",
    "colors": [{"h": [345, 15], "s": [0.5, 1], "v": [0.3, 1], "share": 1.0}],
    "size_m": [[0.06, 0.085]] * 3,
}
DISH = {
    "name": "bowl",
    "kind": "container",
    "colors": [{"h": [15, 40], "s": [0.4, 0.8], "v": [0.2, 0.7], "share": 1.0}],
    "size_m": [[0.16, 0.2], [0.16, 0.2], [0.07, 0.09]],
    "shape": "round",
    "height_m": [0.07, 0.09],
}
PEN = {
    "name": "pen",
    "kind": "object",
    "colors": [{"h": [215, 240], "s": [0.5, 1], "v": [0.3, 1], "share": 1.0}],
    "size_m": [[0.11, 0.15], [0.012, 0.022], [0.012, 0.022]],
}


def centre(out):
    return np.array([out["target_obb"]["center"][a] for a in "xyz"])


@pytest.fixture(scope="module")
def alone():
    return scene(ball(-0.12, 0.04, 0.036), bowl(*BOWL))


def test_measures_an_object_and_its_surroundings(alone):
    out = see.locate(alone, APPLE)
    assert out["route"] == "located"
    assert centre(out) == pytest.approx([-0.12, 0.04, 0.036], abs=0.004)
    assert out["top_z"] == pytest.approx(0.072, abs=0.003)
    assert out["support_z"] == pytest.approx(0, abs=0.001)
    points = np.array(json.loads(out["points_json"]))
    assert 50 < len(points) <= 400
    assert np.abs(np.linalg.norm(points - [-0.12, 0.04, 0.036], axis=1) - 0.036).max() < 0.004
    assert out["place"] == ""


def test_measures_a_container(alone):
    out = see.locate(alone, DISH)
    assert out["route"] == "located"
    opening = out["opening_center"]
    assert [opening["x"], opening["y"]] == pytest.approx(BOWL, abs=0.003)
    assert opening["z"] == out["rim_z"] == pytest.approx(RIM, abs=0.002)
    assert out["target_obb"]["extent"]["x"] == pytest.approx(RADIUS, abs=0.004)


def test_outlines_the_table(alone):
    corners = np.array(json.loads(see.locate(alone, APPLE)["table_json"]))
    assert corners.min(0) == pytest.approx(CORNERS[0], abs=0.02)
    assert corners.max(0) == pytest.approx(CORNERS[1], abs=0.02)


@pytest.mark.parametrize(
    ("things", "place"),
    [
        ([ball(0.12, 0.04, 0.044)], "in"),
        ([ball(0.10, 0.05, 0.034, YELLOW, 0.026), ball(0.10, 0.05, 0.096)], "rim"),
        ([ball(0.10, -0.077, 0.036)], "beside"),
        ([ball(-0.12, 0.04, 0.036)], "away"),
    ],
)
def test_says_where_the_object_lies(things, place):
    out = see.locate(scene(bowl(*BOWL), *things), APPLE, None, DISH)
    assert (out["route"], out["place"]) == ("located", place)
    assert (out["below_rim"] > 0) == (place != "rim")


@pytest.mark.parametrize(
    "things", [[], [ball(0.12, 0.04, 0.044, BLUE)], [ball(0.12, 0.04, 0.025, RED, 0.017)]]
)
def test_an_empty_container_or_another_thing_in_it_is_no_match(things):
    out = see.locate(scene(bowl(*BOWL), *things), APPLE, None, DISH)
    assert out["route"] == "not_found"
    assert "apple" in out["reason"]


def test_a_pen_that_leans_on_the_rim_keeps_its_length():
    a, b = np.array([0.055, 0.05, 0.018]), np.array([0.155, 0.05, 0.075])
    out = see.locate(scene(bowl(*BOWL), rod(a, b, BLUE)), PEN, None, DISH)
    assert (out["route"], out["place"]) == ("located", "in")
    assert centre(out)[:2] == pytest.approx((a + b)[:2] / 2, abs=0.008)


def test_a_pen_half_under_something_goes_on_to_its_known_length():
    pen = rod([0.035, 0.05, 0.017], [0.150, 0.05, 0.017], BLUE)
    out = see.locate(scene(bowl(*BOWL), pen, ball(0.135, 0.045, 0.060)), PEN, None, DISH)
    assert (out["route"], out["place"]) == ("located", "in")
    assert out["hidden_fraction"] > 0.2
    assert 2 * out["target_obb"]["extent"]["x"] == pytest.approx(0.131, abs=0.015)
    assert max(p[0] for p in json.loads(out["points_json"])) < 0.13


def test_a_long_propped_piece_with_three_points_in_each_centimetre_is_measured():
    along = np.linspace(-0.06, 0.06, 36)
    sparse = np.c_[along, np.tile([-0.004, 0, 0.004], 12), 0.05 + 0.4 * along]
    box = see._box(sparse, np.zeros(3), np.zeros((0, 3)), PEN["size_m"])
    assert box["propped"]
    assert box["slope"] == pytest.approx(0.4, abs=0.02)
    assert 0 < box["bottom"] < box["top"]


@pytest.mark.parametrize(("tilt", "place"), [(0.0, "in"), (0.2, "tilted")])
def test_a_container_that_is_lifted_on_one_side_is_told_apart(tilt, place):
    c, s = np.cos(tilt), np.sin(tilt)
    foot = np.array([BOWL[0] - RADIUS, BOWL[1], 0])

    def lifted(p, far):
        q = p - foot
        return far(
            np.stack([c * q[..., 0] + s * q[..., 2], q[..., 1], c * q[..., 2] - s * q[..., 0]], -1)
            + foot
        )

    color, far = bowl(*BOWL)
    apple = ball(0.115, 0.05, 0.05 + 0.1 * np.tan(tilt))
    out = see.locate(scene((color, lambda p: lifted(p, far)), apple), APPLE, None, DISH)
    assert (out["route"], out["place"]) == ("located", place)


def test_two_alike_are_ambiguous():
    out = see.locate(scene(ball(-0.12, 0.04, 0.036), ball(0.12, 0.04, 0.036)), APPLE)
    assert out["route"] == "ambiguous"
    out = see.locate(
        scene(ball(-0.12, 0.04, 0.036), ball(0.12, 0.04, 0.036)),
        {**APPLE, "near": {"x": 0.12, "y": 0.04}, "radius_m": 0.08},
    )
    assert out["route"] == "located"
    assert centre(out)[0] == pytest.approx(0.12, abs=0.004)


@pytest.mark.parametrize("gone", [0.0, np.nan])
def test_missing_depth_leaves_a_hole_not_a_miss(alone, gone):
    rng = np.random.default_rng(1)
    cameras = []
    for cam in alone["cameras"]:
        depth = np.where(rng.random(cam["depth"].shape) < 0.25, gone, cam["depth"])
        cameras.append({**cam, "depth": depth})
    out = see.locate({"cameras": cameras}, APPLE)
    assert out["route"] == "located"
    assert centre(out) == pytest.approx([-0.12, 0.04, 0.036], abs=0.005)


def test_a_description_from_one_layout_holds_in_another(alone):
    apple = derive(alone, (-0.12, 0.04), name="apple")
    dish = derive(alone, BOWL, name="bowl", kind="container")
    assert dish["shape"] == "round"
    out = see.locate(scene(bowl(-0.1, 0.0), ball(-0.09, 0.01, 0.044)), apple, None, dish)
    assert (out["route"], out["place"]) == ("located", "in")
    assert centre(out)[:2] == pytest.approx([-0.09, 0.01], abs=0.004)


def test_takes_one_observation_and_nothing_else(alone):
    calls = []

    class Station:
        def tool(self, name, **kwargs):
            calls.append((name, kwargs))
            return alone

    out = see.run(Station(), json.dumps(APPLE), container_json=json.dumps(DISH))
    assert calls == [("robot.get_observation", {})]
    assert (out["route"], out["place"]) == ("located", "away")
    json.dumps(out)


def _without_rim(observation, half):
    """The same frames without depth along the bowl's rim, up to this far [deg] either side of +x."""
    cameras = []
    for cam, view in zip(observation["cameras"], see._views(observation), strict=True):
        x, y = np.moveaxis(np.nan_to_num(view["xyz"][..., :2], nan=9) - BOWL, -1, 0)
        gone = np.abs(np.hypot(x, y) - RADIUS) < 0.012
        gone &= np.abs(np.degrees(np.arctan2(y, x))) < half
        cameras.append({**cam, "depth": np.where(gone, 0.0, cam["depth"])})
    return {"cameras": cameras}


@pytest.mark.parametrize("half", [60, 90])
def test_contents_as_high_as_the_rim_and_in_its_colour_do_not_pull_the_outline(half):
    look = scene(bowl(*BOWL), ball(0.13, 0.05, 0.05, BROWN, 0.04))
    out = see.locate(_without_rim(look, half), DISH)
    assert out["route"] == "located"
    assert [out["opening_center"][a] for a in "xy"] == pytest.approx(BOWL, abs=0.004)
    assert out["target_obb"]["extent"]["x"] == pytest.approx(RADIUS, abs=0.004)


def test_a_block_as_large_as_the_container_is_no_container():
    block = (
        BROWN,
        lambda p: np.maximum(
            np.hypot(p[..., 0] - BOWL[0], p[..., 1] - BOWL[1]) - RADIUS, p[..., 2] - RIM
        ),
    )
    assert see.locate(scene(block), DISH)["route"] == "not_found"
