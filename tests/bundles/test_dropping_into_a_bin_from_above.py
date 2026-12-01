"""dropping-into-a-bin-from-above: drop vs place choice, release height and landing check against a fake station."""

from __future__ import annotations

import pytest
from gap.testing import FakeContext

BUNDLE = "dropping-into-a-bin-from-above"
ROT = {"w": 0.0, "x": 1.0, "y": 0.0, "z": 0.0}


@pytest.fixture(scope="module")
def drop(skills_registry):
    b = skills_registry.get(BUNDLE)
    assert b.kind == "skill"
    return b.canonical_scripts["drop_into_bin"].module


class Station:
    def __init__(self, held=True, land=(0.5, 0.0, 0.02), refuse=False, timeout_off=None):
        self.hand = [0.3, 0.0, 0.2]
        self.timeout_off = timeout_off
        self.held = held
        self.land = land
        self.refuse = refuse
        self.z_open = None

    def tools(self):
        def go(pose, **_):
            if self.refuse:
                return {"outcome": "unreachable", "reason": "ik"}
            self.hand = [pose["position"][k] for k in "xyz"]
            if self.timeout_off is not None:
                self.hand[0] += self.timeout_off
                return {"outcome": "timeout", "reached": False}
            return {"outcome": "reached"}

        def opened(**_):
            self.held = False
            self.z_open = self.hand[2]

        return {
            "robot.get_ee_pose": lambda **_: {
                "pose": {"position": dict(zip("xyz", self.hand, strict=True)), "rotation": ROT}
            },
            "robot.go_to_pose_cartesian": go,
            "robot.open_gripper": opened,
            "robot.describe_gripper": lambda **_: {
                "width_fit": {"at_open_m": 0.08, "at_closed_m": 0.002}
            },
            "robot.get_gripper": lambda **_: {"position": 0.4 if self.held else 0.0},
            "cam.locate": lambda **_: {"obb": {"center": list(self.land)}},
        }


ARGS = dict(
    rim_center=[0.5, 0.0, 0.10],
    opening_half_extents=[0.08, 0.06],
    object_half_extents=[0.015, 0.015, 0.015],
    bottom_below_tool_m=0.02,
    locate_tool="cam.locate",
)


def test_drop_releases_a_margin_over_the_rim_and_lands(drop):
    st = Station()
    out = drop.run(FakeContext(st.tools()), **ARGS)
    assert out["route"] == "landed" and out["mode"] == "drop"
    assert st.z_open == pytest.approx(0.10 + drop.DROP_MARGIN + 0.02)
    assert st.hand[2] == pytest.approx(0.10 + drop.CRUISE_ABOVE_RIM + 0.02)


def test_landing_outside_is_missed(drop):
    st = Station(land=(0.62, 0.0, 0.0))
    assert drop.run(FakeContext(st.tools()), **ARGS)["route"] == "missed"


def test_small_opening_places_on_the_floor(drop):
    st = Station()
    out = drop.run(
        FakeContext(st.tools()),
        **{**ARGS, "opening_half_extents": [0.025, 0.025]},
        bin_floor_z=0.01,
    )
    assert out["mode"] == "place" and out["route"] == "landed"
    assert st.z_open == pytest.approx(0.01 + drop.PLACE_ABOVE_FLOOR + 0.02)


def test_small_opening_without_floor_is_unreachable(drop):
    out = drop.run(
        FakeContext(Station().tools()), **{**ARGS, "opening_half_extents": [0.025, 0.025]}
    )
    assert out["route"] == "unreachable" and "room" in out["detail"]


def test_empty_hand(drop):
    assert drop.run(FakeContext(Station(held=False).tools()), **ARGS)["route"] == "dropped_early"


def test_refused_carry(drop):
    out = drop.run(FakeContext(Station(refuse=True).tools()), **ARGS)
    assert out["route"] == "unreachable" and "carry" in out["detail"]


def test_timeout_within_tolerance_counts_as_arrived(drop):
    st = Station(timeout_off=0.002)
    assert drop.run(FakeContext(st.tools()), **ARGS)["route"] == "landed"


def test_timeout_far_off_is_unreachable(drop):
    st = Station(timeout_off=0.05)
    assert drop.run(FakeContext(st.tools()), **ARGS)["route"] == "unreachable"


def test_drop_release_height_is_over_the_rim_even_with_a_floor(drop):
    out = drop.run(FakeContext(Station().tools()), **ARGS, bin_floor_z=0.01)
    assert out["mode"] == "drop"
    assert out["release_height_m"] == pytest.approx(drop.DROP_MARGIN)
