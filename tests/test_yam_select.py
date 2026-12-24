"""Check YAM discovery, proposal ports and read-only candidate selection."""

import runpy

import pytest
from conftest import REPO

from roboskillhub.catalog import load_catalog
from roboskillhub.index import bundle_record
from roboskillhub.search import select

SKILLS = REPO / "skills"
propose = runpy.run_path(str(SKILLS / "proposing-short-axis-grasps/scripts/propose_short_axis.py"))[
    "run"
]
choose = runpy.run_path(str(SKILLS / "selecting-a-yam-grasp/scripts/yam_select.py"))["run"]
BOX = {
    "center": {"x": 0.42, "y": 0.0, "z": 0.025},
    "extent": {"x": 0.03, "y": 0.02, "z": 0.025},
    "orientation": {"w": 1, "x": 0, "y": 0, "z": 0},
}


class Arm:
    def __init__(self, reachable):
        self.reachable = reachable
        self.paths = []
        self.headings = []

    def tool(self, name, **args):
        if name == "robot.grasp_frame":
            self.headings.append(args["close_heading_deg"])
            return {"rotation": {"heading": self.headings[-1]}}
        assert name == "robot.check_motion_path"
        assert args.keys() == {"poses"}
        self.paths.append(args["poses"])
        return {"reachable": self.reachable == len(self.paths), "reason": "unreachable"}


@pytest.mark.parametrize("index", [1, 2, 3, 4])
def test_two_orientations_and_ordered_positions(index):
    arm = Arm(index)
    candidates = propose(None, BOX)
    chosen = choose(arm, candidates["positions_json"], candidates["close_heading_deg"], 0.14, 0.12)
    assert chosen["route"] == "selected"
    assert chosen["grasp_point"] == candidates["positions"][(index - 1) // 2]
    heading = chosen["close_heading_deg"]
    assert heading == (90 if index % 2 else -90)
    assert [p["position"]["z"] for p in arm.paths[-1]] == [0.14, 0.025, 0.12]
    assert all(p["rotation"] == {"heading": heading} for p in arm.paths[-1])
    assert arm.headings == [90, -90][:index]


def test_declined_or_unreachable_proposals():
    arm = Arm(None)
    declined = propose(None, BOX, gripper={"max_grasp_width_m": 0.03})
    assert declined["route"] == "declined"
    assert choose(arm, declined["positions_json"], 0, 0.12, 0.12)["route"] == "none_reachable"
    assert arm.paths == arm.headings == []
    result = choose(arm, propose(None, BOX)["positions_json"], -90, 0.12, 0.12)
    assert result["route"] == "none_reachable"
    assert result["reason"] == "unreachable"
    assert arm.headings == [-90, 90]


def test_yam_recipe_and_portable_index():
    catalog = load_catalog(REPO)
    recipe = catalog.recipes["pick-place-with-yam"]
    names = {node["skill"] for node in recipe.skill_nodes.values()}
    for query in ("把香蕉放进碗里", "Put the block in the tray"):
        assert names <= set(select(catalog, query, embodiment="yam_captured").names)
    panda = select(catalog, "Pick and place", embodiment="panda")
    assert names - {"proposing-short-axis-grasps"} <= set(panda.excluded)
    for name in names:
        item = bundle_record(catalog.get(name), catalog)
        assert item["tier"] == "camera_only"
        assert item["canonical_scripts"]
        assert all(
            (REPO / item["path"] / path).is_file() for path in item["canonical_scripts"].values()
        )
        assert all(tool.startswith("robot.") for tool in item["connector_tools"])
    assert not bundle_record(catalog.get("proposing-short-axis-grasps"), catalog)["connector_tools"]
