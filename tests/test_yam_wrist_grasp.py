"""A synthetic round target in a registered wrist image, with the arm bound by the caller."""

import json
import runpy
from pathlib import Path

import numpy as np
import pytest
import yaml

SKILL = Path(__file__).parents[1] / "skills/grasping-with-wrist-depth"
pick = runpy.run_path(str(SKILL / "scripts/yam_wrist_grasp.py"))["run"]
DOWN = {"x": 1.0, "y": 0.0, "z": 0.0, "w": 0.0}
TARGET = {
    "center": {"x": 0.3, "y": 0.1, "z": 0.03},
    "extent": dict.fromkeys("xyz", 0.03),
    "orientation": {"x": 0, "y": 0, "z": 0, "w": 1},
}
PLAN = {"x": 0.3, "y": 0.1, "z": 0.012}


def sphere(side, offset):
    """Intersect pinhole rays with a sphere whose centre differs from the plan."""
    v, u = np.mgrid[:120, :160]
    rays = np.stack([(u - 80) / 145, (v - 60) / 145, np.ones_like(u)], axis=-1)
    center = np.array([offset, 0.0, 0.17])
    a = np.sum(rays * rays, axis=-1)
    b = rays @ center
    d = b**2 - a * (center @ center - 0.03**2)
    z = np.where(d > 0, (b - np.sqrt(np.maximum(d, 0))) / a, np.nan)
    return {
        "name": side + "_wrist",
        "pose": {"position": {"x": 0.3, "y": 0.1, "z": 0.2}, "rotation": DOWN},
        "depth": z,
        "intrinsics": [[145, 0, 80], [0, 145, 60], [0, 0, 1]],
    }


class Hand:
    def __init__(self, frames):
        self.frames = iter(frames)
        self.poses = []
        self.jaw = 1.0
        self.closed = 0

    def tool(self, name, **kw):
        if name == "robot.look":
            return {"cameras": next(self.frames)}
        if name == "robot.grasp_frame":
            return {"stroke": 0.094, "rotation": DOWN}
        if name == "robot.go_to_pose":
            self.poses.append(kw["pose"])
            return {"outcome": "reached"}
        if name == "robot.get_ee_pose":
            return {"pose": self.poses[-1]}
        if name == "robot.set_gripper":
            self.closed += int(kw["position"] == 0.0)
            self.jaw = max(kw["position"], 0.55)
            return {}
        if name == "robot.get_gripper":
            return {"measured": True, "position": self.jaw}
        assert name == "robot.wait_steps"
        return {}


def run(arm, box=TARGET, **args):
    return pick(
        arm,
        target_obb=box,
        grasp_point=PLAN,
        close_heading_deg=90,
        hover_z=0.10,
        lift_z=0.14,
        close_steps=1,
        **args,
    )


@pytest.mark.parametrize("side", ["left", "right"])
def test_follows_two_observations_and_shifts_the_lift(side):
    arm = Hand([[sphere(side, 0.009)], [sphere(side, 0.017)]])
    lift = {"position": dict(PLAN, z=0.14), "rotation": DOWN}
    out = run(arm, lift_pose=lift, object_position=TARGET["center"])
    assert out["route"] == "possible_hold"
    assert out["wrist_views"] == out["wrist_fits"] == 2
    assert out["wrist_shift"]["x"] == pytest.approx(0.017, abs=0.002)
    assert out["wrist_shift"]["z"] == 0
    x = [p["position"]["x"] for p in arm.poses]
    assert x[0] < x[1] < x[2]
    assert x[2] == pytest.approx(x[3])
    assert out["object_offset"]["x"] == pytest.approx(0)
    assert arm.closed == 1


def test_keep_first_fit_if_second_image_drops_out():
    out = run(Hand([[sphere("left", -0.012)], []]))
    assert (out["wrist_views"], out["wrist_fits"]) == (2, 1)
    assert out["wrist_shift"]["x"] == pytest.approx(-0.012, abs=0.002)


def test_missing_or_invalid_depth_preserves_grasp():
    hand = Hand([[{"name": "left_wrist"}], [dict(sphere("left", 0), depth=None)]])
    out = run(hand)
    assert (out["wrist_views"], out["wrist_fits"]) == (2, 0)
    assert hand.poses[-2]["position"] == PLAN
    assert out["route"] == "possible_hold"


def test_long_object_preserves_selected_section():
    arm = Hand([])
    out = run(arm, dict(TARGET, extent={"x": 0.052, "y": 0.031, "z": 0.030}))
    assert (out["wrist_views"], out["wrist_fits"]) == (0, 0)
    assert arm.poses[-2]["position"] == PLAN
    assert len(arm.poses) == 3


def test_example_io_matches_skill():
    gap = yaml.safe_load((SKILL / "SKILL.md").read_text().split("---", 2)[1])["gap"]
    example = json.loads((SKILL / gap["examples"][0]["path"]).read_text())
    assert example["inputs"] == gap["required_inputs"]
    assert set(example["outputs"]) == set(gap["produces_outputs"])
    assert "robot.look" in gap["allowed_tools"]
