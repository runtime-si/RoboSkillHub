"""pointnetgpd bundle: hand-frame regions, the validity check, candidate sampling and the geometric
scorer on synthetic pens, with the network not loaded."""

from __future__ import annotations

import numpy as np
import pytest
from gap_core.errors import ToolError


@pytest.fixture(scope="module")
def pg(skills_registry):
    return skills_registry.get("pointnetgpd").tools_module


def pen(length=0.13, radius=0.006, table=0.0, n=1500, yaw=0.0, seed=0):
    """Upper half of a cylinder lying on the table along heading ``yaw`` (what a camera above sees)."""
    rng = np.random.default_rng(seed)
    s = rng.uniform(-length / 2, length / 2, n)
    a = rng.uniform(0, np.pi, n)
    local = np.stack([s, radius * np.cos(a), table + radius + radius * np.sin(a)], 1)
    c, si = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -si, 0], [si, c, 0], [0, 0, 1]])
    return local @ rot.T


def test_regions_split_closing_fingers_and_palm(pg):
    g = pg.YAM_LINEAR_4310
    local = np.array(
        [
            [-0.01, 0.0, 0.0],  # mid-jaw
            [-0.01, g["max_opening"] / 2 + 0.001, 0.0],  # in a finger
            [-g["finger_length"] - 0.005, 0.0, 0.0],  # in the palm
            [0.005, 0.0, 0.0],  # past the tips
            [-0.01, 0.0, g["finger_width"]],  # beside the pads
        ]
    )
    r = pg.regions(local, g)
    assert r["closing"].tolist() == [True, False, False, False, False]
    assert r["fingers"].tolist() == [False, True, False, False, False]
    assert r["palm"].tolist() == [False, False, True, False, False]


def test_check_accepts_a_top_down_grasp_across_a_pen(pg):
    pts = pen()
    frame = pg.hand_frame([0, 0, -1], [0, 1, 0])
    centre = np.array([0.0, 0.0, 0.004])
    chk = pg.check_grasp(pts, centre, frame, table_z=0.0)
    assert chk["valid"], chk["reasons"]
    assert chk["span"] == pytest.approx(0.012, abs=0.002)


def test_check_rejects_closing_along_the_pen(pg):
    pts = pen()
    frame = pg.hand_frame([0, 0, -1], [1, 0, 0])
    chk = pg.check_grasp(pts, np.array([0.0, 0.0, 0.004]), frame, table_z=0.0)
    assert not chk["valid"]
    assert "collision" in chk["reasons"]


def test_check_rejects_fingertips_in_the_table_and_empty_jaws(pg):
    pts = pen()
    frame = pg.hand_frame([0, 0, -1], [0, 1, 0])
    low = pg.check_grasp(pts, np.array([0.0, 0.0, 0.001]), frame, table_z=0.0)
    assert "table" in low["reasons"]
    empty = pg.check_grasp(pts, np.array([0.0, 0.2, 0.004]), frame, table_z=0.0)
    assert "few_points" in empty["reasons"]


def test_check_rejects_an_object_wider_than_the_opening(pg):
    pts = pen(radius=0.03)
    frame = pg.hand_frame([0, 0, -1], [0, 1, 0])
    chk = pg.check_grasp(pts, np.array([0.0, 0.0, 0.04]), frame, table_z=0.0)
    assert not chk["valid"]


@pytest.mark.parametrize("yaw", [0.0, 0.7, 2.0])
def test_propose_closes_across_the_pen(pg, yaw):
    pts = pen(yaw=yaw)
    r = pg.propose(pts, table_z=0.0, score="geometry", n_samples=40, seed=1)
    assert r["n_valid"] > 0
    top = r["grasps"][0]
    axis = np.array([np.cos(yaw), np.sin(yaw)])
    across = np.degrees(np.arccos(abs(float(np.dot(top["closing_axis"][:2], axis)))))
    assert across > 60
    assert top["tilt_deg"] <= 30.5
    assert top["network_score"] is None
    frame = np.array(top["rotation"]).T
    assert pg.check_grasp(pts, np.array(top["position"]), frame, table_z=0.0)["valid"]


def test_propose_honours_a_narrower_gripper(pg):
    pts = pen(radius=0.009)
    r = pg.propose(
        pts, table_z=0.0, score="geometry", n_samples=40, gripper={"max_open_width_m": 0.015}
    )
    assert r["n_valid"] == 0


def test_propose_refuses_too_few_points_and_bad_scorer(pg):
    with pytest.raises(ToolError):
        pg.propose(np.zeros((5, 3)))
    with pytest.raises(ToolError):
        pg.propose(pen(), score="vibes")


def test_check_tool_reports_reasons(pg):
    out = pg.check(pen(), [0.0, 0.0, 0.004], [0, 0, -1], [1, 0, 0], table_z=0.0)
    assert out["valid"] is False and "collision" in out["reasons"]


def test_import_does_not_load_torch(pg):
    import sys

    assert pg._model is None
    assert "torch" not in sys.modules or pg._classes is None
