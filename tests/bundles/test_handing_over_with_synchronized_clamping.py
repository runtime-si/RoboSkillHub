"""handing-over-with-synchronized-clamping with a fake two-arm robot."""

from __future__ import annotations

import pytest
from gap.testing import FakeContext
from gap_core.errors import ToolError

DOWN = {"w": 0.0, "x": 1.0, "y": 0.0, "z": 0.0}
POSE = {"position": {"x": 0.3, "y": 0.0, "z": 0.25}, "rotation": DOWN}


@pytest.fixture()
def ho(skills_registry):
    mod = (
        skills_registry.get("handing-over-with-synchronized-clamping")
        .canonical_scripts["clamp_handover"]
        .module
    )
    mod.CLEARANCE = lambda ctx, arm, other, poses, grip=1.0: (0.05, "fake")
    yield mod
    mod.CLEARANCE = mod.clearance


class Two:
    """Arm 0 holds the object; the receiver's grip catches it unless miss; slip drops it when the giver opens."""

    def __init__(self, miss=False, slip=False, refuse=False, giver_empty=False, ik=None):
        self.ik = ik or (lambda arm_id, p: True)
        self.width = {0: 0.0 if giver_empty else 0.4, 1: 1.0}
        self.miss, self.slip, self.refuse = miss, slip, refuse
        self.log = []

    def tools(self):
        return {
            "robot.get_gripper": lambda arm_id=0, **_: {"position": self.width[arm_id]},
            "robot.open_gripper": self.open,
            "robot.close_gripper": self.close,
            "robot.go_to_pose": self.go,
            "robot.get_ee_pose": lambda arm_id=0, **_: {
                "pose": {"position": {"x": 0.3, "y": 0.1, "z": 0.25}, "rotation": DOWN}
            },
            "robot.wait_steps": {},
            "robot.go_to_pose_cartesian": self.go,
            "robot.solve_ik": lambda pose, arm_id=0, **_: {
                "success": self.ik(arm_id, pose["position"])
            },
        }

    def open(self, arm_id=0, **_):
        self.log.append(("open", arm_id))
        if arm_id == 0 and self.slip:
            self.width[1] = 0.0
        self.width[arm_id] = 1.0
        return {}

    def close(self, arm_id=0, **_):
        self.log.append(("close", arm_id))
        self.width[arm_id] = 0.0 if self.miss and arm_id == 1 else 0.4
        return {}

    def go(self, pose, arm_id=0, **_):
        self.log.append(("go", arm_id))
        if self.refuse and arm_id == 1:
            raise ToolError("robot.go_to_pose", "unreachable")
        return {"reached": True}


def test_giver_opens_only_after_the_receiver_holds(ho):
    two = Two()
    out = ho.run(FakeContext(two.tools()), receiver_pose=POSE)
    assert out["route"] == "handed_over"
    assert two.log.index(("close", 1)) < two.log.index(("open", 0))


def test_receiver_miss_keeps_the_giver_holding(ho):
    two = Two(miss=True)
    out = ho.run(FakeContext(two.tools()), receiver_pose=POSE)
    assert out["route"] == "receiver_missed" and ("open", 0) not in two.log and two.width[0] == 0.4


def test_slip_after_release_is_dropped(ho):
    out = ho.run(FakeContext(Two(slip=True).tools()), receiver_pose=POSE)
    assert out["route"] == "dropped"


def test_nothing_in_the_giver_and_unreachable(ho):
    assert (
        ho.run(FakeContext(Two(giver_empty=True).tools()), receiver_pose=POSE)["route"] == "dropped"
    )
    out = ho.run(FakeContext(Two(refuse=True).tools()), receiver_pose=POSE)
    assert out["route"] == "unreachable" and "receiver pre-grasp" in out["detail"]


def test_bad_arms(ho):
    with pytest.raises(ValueError, match="differ"):
        ho.run(FakeContext({}), receiver_pose=POSE, giver_arm=1, receiver_arm=1)


def test_unreachable_point_moves_along_the_line(ho):
    # the receiver reaches nothing with y > 0.0 + 1 mm: the point moves towards it (-y here)
    two = Two(ik=lambda arm, p: arm == 0 or p["y"] <= -0.02)
    out = ho.run(FakeContext(two.tools()), receiver_pose=POSE)
    assert out["route"] == "handed_over" and out["handover_shift_m"] == pytest.approx(0.03)
    assert two.log[0] == ("go", 0)


def test_nowhere_reachable_moves_nothing(ho):
    two = Two(ik=lambda arm, p: arm == 0)
    out = ho.run(FakeContext(two.tools()), receiver_pose=POSE)
    assert out["route"] == "unreachable" and not [e for e in two.log if e[0] == "go"]
    assert ("open", 0) not in two.log


def test_measured_margin_backs_off_and_tries_another_approach(ho):
    reads = iter(
        [(0.05, "p")] * 3 + [(0.004, "link3-link2")] * 3 + [(0.05, "p")] * 3 + [(0.03, "m")] * 3
    )
    ho.CLEARANCE = lambda ctx, arm, other, poses, grip=1.0: next(reads)
    two = Two()
    out = ho.run(FakeContext(two.tools()), receiver_pose=POSE)
    assert out["route"] == "handed_over" and out["approach_yaw_deg"] == 25.0
    assert out["min_clearance_m"] == pytest.approx(0.03) and "4.0 mm" in out["detail"]


def test_no_approach_keeps_the_margin(ho):
    ho.CLEARANCE = lambda ctx, arm, other, poses, grip=1.0: (0.002, "link6-link6")
    two = Two()
    out = ho.run(FakeContext(two.tools()), receiver_pose=POSE)
    assert (
        out["route"] == "no_clearance"
        and ("open", 0) not in two.log
        and ("close", 1) not in two.log
    )


def test_closing_jaws_are_checked_down_to_the_giver_opening(ho):
    # open jaws clear the giver; at the giver's opening (0.4) the tips come within 2 mm at yaw 0
    seen, yawed = [], [False]

    def clearance(ctx, arm, other, poses, grip=1.0):
        seen.append(round(grip, 2))
        if poses:
            yawed[0] = poses[-1]["rotation"] != DOWN
        return (0.002 if grip < 0.5 and not yawed[0] else 0.03), "tip_left-tip_right"

    ho.CLEARANCE = clearance
    two = Two()
    out = ho.run(FakeContext(two.tools()), receiver_pose=POSE)
    assert out["route"] == "handed_over" and out["approach_yaw_deg"] == 25.0
    assert min(seen) == pytest.approx(0.4) and max(seen) == 1.0
    assert "predicted 2.0 mm" in out["detail"] and "jaws 0.40" in out["detail"]


def test_unreachable_names_the_arm(ho):
    out = ho.run(FakeContext(Two(ik=lambda arm, p: arm == 0).tools()), receiver_pose=POSE)
    assert out["route"] == "unreachable" and "receiver 9" in out["detail"]


def _quat(m):
    import numpy as np

    w = np.sqrt(max(1e-12, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    if w > 1e-3:
        return {
            "w": w,
            "x": (m[2, 1] - m[1, 2]) / (4 * w),
            "y": (m[0, 2] - m[2, 0]) / (4 * w),
            "z": (m[1, 0] - m[0, 1]) / (4 * w),
        }
    i = int(np.argmax(np.diag(m)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(max(1e-12, 1 + m[i, i] - m[j, j] - m[k, k])) * 2
    q = [0.0] * 4
    q[0] = (m[k, j] - m[j, k]) / s
    q[1 + i] = s / 4
    q[1 + j] = (m[j, i] + m[i, j]) / s
    q[1 + k] = (m[k, i] + m[i, k]) / s
    return dict(zip("wxyz", q, strict=True))


class Held(Two):
    """Two, plus a grasp frame (tool x closes, tool z approaches) and the giver holding a box top-down
    8 mm above its centre, jaws across world x."""

    def __init__(self, half=(0.015, 0.015, 0.015), **kw):
        super().__init__(**kw)
        self.obb = {
            "center": {"x": 0.3, "y": 0.1, "z": 0.242},
            "extent": dict(zip("xyz", half, strict=True)),
            "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
        }
        self.goes = []

    def frame(self, approach=None, close_heading_deg=0.0, arm_id=0, **_):
        import math

        import numpy as np

        a = np.array([approach[k] for k in "xyz"]) if approach else np.array([0.0, 0.0, -1.0])
        a = a / np.linalg.norm(a)
        h = math.radians(close_heading_deg)
        c = np.array([math.cos(h), math.sin(h), 0.0])
        c = c - np.dot(c, a) * a
        c = c / np.linalg.norm(c)
        m = np.stack([c, np.cross(a, c), a], axis=1)
        flip = np.stack([-c, np.cross(a, -c), a], axis=1)
        vec = lambda v: dict(zip("xyz", map(float, v), strict=True))  # noqa: E731
        return {
            "rotation": _quat(m),
            "rotation_flipped": _quat(flip),
            "approach": vec(a),
            "close_axis": vec(c),
        }

    def go(self, pose, arm_id=0, **_):
        self.goes.append((arm_id, pose["position"]))
        return super().go(pose, arm_id=arm_id)

    def tools(self):
        t = super().tools()
        t["robot.grasp_frame"] = self.frame
        return t


def test_boxes_overlap(ho):
    import numpy as np

    eye, half = np.eye(3), np.array([0.01, 0.01, 0.01])
    a = (np.zeros(3), eye, half)
    assert ho.boxes_overlap(a, (np.array([0.019, 0, 0]), eye, half))
    assert not ho.boxes_overlap(a, (np.array([0.021, 0, 0]), eye, half))
    assert ho.boxes_overlap(a, (np.array([0.021, 0, 0]), eye, half), gap=0.002)
    c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
    turned = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    assert ho.boxes_overlap(a, (np.array([0.0235, 0, 0]), turned, half))
    assert not ho.boxes_overlap(a, (np.array([0.025, 0, 0]), turned, half))


def test_receiver_grasps_the_far_band_square_to_the_giver(ho):
    two = Held()
    out = ho.run(FakeContext(two.tools()), object_obb=two.obb)
    assert out["route"] == "handed_over", out["detail"]
    grasp = [p for arm, p in two.goes if arm == 1][-1]
    # far band centre: 30 % of 30 mm below the centre, the giver's tool centre being 8 mm above it
    assert grasp["z"] == pytest.approx(0.242 - 0.009)
    assert "close |cos| 0.00" in out["detail"] and "tilt 0" in out["detail"]


def test_no_receiver_grasp_when_only_the_giver_axis_fits(ho):
    # 100 mm along y: the receiver can only close across x, on the giver's faces, and every tilt overlaps
    two = Held(half=(0.015, 0.05, 0.015))
    out = ho.run(FakeContext(two.tools()), object_obb=two.obb)
    assert out["route"] == "no_clearance" and "overlap the giver" in out["detail"]
    assert not two.goes and ("open", 0) not in two.log


def test_giver_turns_its_jaws_towards_the_receiver(ho):
    # the giver closes across world x; the receiver stands 0.3 m off in -y: a quarter turn first
    two = Held()
    tools = two.tools()
    giver_pose = tools["robot.get_ee_pose"]
    tools["robot.get_ee_pose"] = lambda arm_id=0, **_: (
        {"pose": {"position": {"x": 0.3, "y": -0.2, "z": 0.25}, "rotation": DOWN}}
        if arm_id == 1
        else giver_pose()
    )
    assert abs(ho.presentation_yaw(FakeContext(tools), two.obb, 0, 1)) == pytest.approx(90.0)
    out = ho.run(FakeContext(tools), object_obb=two.obb)
    assert abs(out["present_yaw_deg"]) == pytest.approx(90.0) and two.goes[0][0] == 0
    assert "turned the object" in out["detail"]
    out = ho.run(FakeContext(tools), object_obb=two.obb, present=False)
    assert out["present_yaw_deg"] == 0.0
