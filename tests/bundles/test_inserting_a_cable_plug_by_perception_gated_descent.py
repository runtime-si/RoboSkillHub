import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from gap.testing import FakeContext

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "skills/inserting-a-cable-plug-by-perception-gated-descent/scripts/gated_insert.py"
spec = importlib.util.spec_from_file_location("gated_insert", PATH)
gi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gi)

FACE_Z = 0.04


def face_cloud(centre, half, square=True, cell=0.0005, span=0.03):
    """Points of a face at FACE_Z with a hole (square side 2*half or round radius half) and its floor 30 mm down."""
    xs = np.arange(-span, span, cell)
    X, Y = np.meshgrid(xs, xs)
    dx, dy = X.ravel(), Y.ravel()
    inside = (np.maximum(abs(dx), abs(dy)) < half) if square else (np.hypot(dx, dy) < half)
    z = np.where(inside, FACE_Z - 0.03, FACE_Z)
    return np.stack([dx + centre[0], dy + centre[1], z], 1)


@pytest.mark.parametrize("square", [True, False])
@pytest.mark.parametrize("off", [(0.002, 0.0), (0.0, -0.006), (0.0057, 0.0057)])
def test_estimate_mouth_finds_the_hole_off_the_prior(square, off):
    true = np.array([0.1 + off[0], -0.2 + off[1]])
    P = face_cloud(true, 0.0091, square)
    r = gi.hole_radius_for_map(0.0182, "square" if square else "round")
    got = gi.estimate_mouth(
        P, np.zeros(len(P), bool), np.array([0.1, -0.2, FACE_Z]), FACE_Z, r, 0.012
    )
    assert got is not None
    assert np.linalg.norm(got[0][:2] - true) < 0.001


def test_estimate_mouth_without_a_hole_is_none():
    xs = np.arange(-0.03, 0.03, 0.0005)
    X, Y = np.meshgrid(xs, xs)
    P = np.stack([X.ravel(), Y.ravel(), np.full(X.size, FACE_Z)], 1)
    r = gi.hole_radius_for_map(0.0182, "square")
    assert (
        gi.estimate_mouth(P, np.zeros(len(P), bool), np.array([0, 0, FACE_Z]), FACE_Z, r, 0.012)
        is None
    )


def test_gate_states():
    lock = np.array([0.0, 0.0, 0.0])
    assert gi.gate(None, lock, lock, 0.002)[0] == "unseen"
    assert gi.gate(np.array([0.003, 0, 0]), lock, lock, 0.002)[0] == "moved"
    assert gi.gate(lock, lock, np.array([0, 0.0025, 0.05]), 0.002)[0] == "off_axis"
    assert gi.gate(np.array([0.001, 0, 0]), lock, np.array([0, 0.001, 0.05]), 0.002)[0] == "hold"


def test_lock_needs_agreeing_estimates():
    e = [np.array([0.0, 0, 0]), np.array([0.0005, 0, 0])]
    assert gi.lock_target(e, 3, 0.0015) is None
    e.append(np.array([0.0, 0.0005, 0]))
    assert gi.lock_target(e, 3, 0.0015) is not None
    e.append(np.array([0.01, 0, 0]))
    assert gi.lock_target(e, 3, 0.0015) is None


def test_square_radius_puts_the_ring_past_the_corners():
    r = gi.hole_radius_for_map(0.0182, "square")
    assert 1.25 * r > 0.0091 * np.sqrt(2) and 0.75 * r < 0.0091


HELD = json.dumps(
    {
        "arm": "left",
        "T_TCP_object": {
            "position": {"x": 0, "y": 0, "z": 0.05},
            "rotation": {"w": 0, "x": 1, "y": 0, "z": 0},
        },
        "tip_offset_m": 0.08,
    }
)  # tip 80 mm down the tool z
DOWN = {"w": 0.0, "x": 1.0, "y": 0.0, "z": 0.0}  # z down


def hole(xy=(0.1, -0.2), axis_down=True):
    rot = DOWN if axis_down else {"w": 1, "x": 0, "y": 0, "z": 0}
    return json.dumps(
        {
            "T_world_mouth": {"position": {"x": xy[0], "y": xy[1], "z": FACE_Z}, "rotation": rot},
            "diameter_m": 0.0182,
            "depth_m": 0.03,
            "shape": "square",
        }
    )


class Arm:
    def __init__(self):
        self.p = np.array([0.1, -0.2, 0.3])

    def pose(self, **_):
        return {"position": dict(zip("xyz", map(float, self.p), strict=True)), "rotation": DOWN}

    def go(self, pose, **_):
        self.p = np.array([pose["position"][k] for k in "xyz"])
        return {"outcome": "reached", "reached": True}


def ctx_for(arm, observation, push_route="inserted", extra=None):
    tools = {
        "robot.get_ee_pose": arm.pose,
        "robot.go_to_pose": arm.go,
        "robot.go_to_pose_cartesian": arm.go,
        "robot.get_observation": observation,
        "robot.open_gripper": {"ok": True},
    }
    tools.update(extra or {})
    return FakeContext(tools)


def test_unreachable_when_axis_not_down():
    arm = Arm()
    out = gi.run(ctx_for(arm, {}), HELD, hole(axis_down=False))
    assert out["route"] == "unreachable"


def test_target_lost_without_a_camera():
    arm = Arm()
    out = gi.run(ctx_for(arm, {"cameras": []}), HELD, hole())
    assert out["route"] == "target_lost"


def _with_fake_perception(monkeypatch, seq):
    """observe() replaced through estimate_mouth: each call pops the next xy (None = unseen)."""
    it = iter(seq)

    def fake(*_a, **_k):
        v = next(it, None)
        return None if v is None else (np.array([v[0], v[1], FACE_Z]), 1.0)

    monkeypatch.setattr(gi, "estimate_mouth", fake)
    view = {
        "name": "left_wrist",
        "rgb": np.zeros((2, 2, 3)),
        "depth": np.full((2, 2), 0.3),
        "intrinsics": [[100, 0, 1], [0, 100, 1], [0, 0, 1]],
        "pose": {"position": {"x": 0, "y": 0, "z": 0.5}, "rotation": DOWN},
    }
    return {"cameras": [view]}


def _fake_push(monkeypatch, depth_by_call):
    calls = iter(depth_by_call)

    class Push:
        @staticmethod
        def run(ctx, hole_centre, hole_axis, peg_in_tcp, pre_insert_pose, insert_depth, **_):
            d = next(calls)
            c = np.array([hole_centre[k] for k in "xyz"])
            tip = c + np.array([0, 0, -1.0]) * d
            ctx.tool(
                "robot.go_to_pose",
                pose={
                    "position": dict(zip("xyz", tip + [0, 0, 0.08], strict=True)),
                    "rotation": DOWN,
                },
            )
            return {"route": "inserted" if d > 0.004 else "stopped_short"}

    real = gi.sibling

    def sib(key):
        return Push if key == "push" else real(key)

    monkeypatch.setattr(gi, "sibling", sib)


def test_inserted_after_locking_off_the_prior(monkeypatch):
    arm = Arm()
    true = (0.106, -0.2)
    obs = _with_fake_perception(monkeypatch, [true] * 20)
    _fake_push(monkeypatch, [0.02])
    out = gi.run(ctx_for(arm, obs), HELD, hole())
    assert out["route"] == "inserted", out["detail"]
    assert abs(out["prior_error"] - 0.006) < 1e-6
    assert out["contact_depth"] == pytest.approx(0.02, abs=1e-6)
    assert out["released"]


def test_gate_failure_relocks(monkeypatch):
    arm = Arm()
    a, b = (0.1, -0.2), (0.104, -0.2)
    obs = _with_fake_perception(monkeypatch, [a, a, a, b, b, b, b] + [b] * 20)
    _fake_push(monkeypatch, [0.02])
    out = gi.run(ctx_for(arm, obs), HELD, hole())
    assert out["route"] == "inserted"
    assert out["realigns"] == 1 and out["locked"]["x"] == pytest.approx(0.104)


def test_target_lost_when_gate_keeps_failing(monkeypatch):
    arm = Arm()
    a = (0.1, -0.2)
    obs = _with_fake_perception(monkeypatch, [a, a, a] + [None] * 200)
    _fake_push(monkeypatch, [0.02])
    out = gi.run(ctx_for(arm, obs), HELD, hole(), max_realign=1)
    assert out["route"] == "target_lost"


def test_blocked_above_seat(monkeypatch):
    arm = Arm()
    obs = _with_fake_perception(monkeypatch, [(0.1, -0.2)] * 200)
    _fake_push(monkeypatch, [-0.003] * 10)
    out = gi.run(ctx_for(arm, obs), HELD, hole(), max_realign=2)
    assert out["route"] == "blocked_above_seat"
    assert out["contact_depth"] < 0


def test_refused_move_is_unreachable(monkeypatch):
    arm = Arm()
    obs = _with_fake_perception(monkeypatch, [(0.1, -0.2)] * 20)
    ctx = ctx_for(
        arm, obs, extra={"robot.go_to_pose": {"outcome": "unreachable", "reached": False}}
    )
    out = gi.run(ctx, HELD, hole())
    assert out["route"] in ("target_lost", "unreachable")
