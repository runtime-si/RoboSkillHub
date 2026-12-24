# SPDX-License-Identifier: Apache-2.0
"""Choose a reachable top-down YAM grasp with the arm's path query."""

import json
from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    route: str
    grasp_point: dict
    close_heading_deg: float
    reason: str


def run(
    ctx: NodeContext,
    positions_json: str,
    close_heading_deg: float,
    hover_z: float,
    lift_z: float,
) -> Output:
    """Consider both parallel-jaw orientations at each station, in proposal order."""
    heading = close_heading_deg
    reverse = heading - 180 if heading >= 0 else heading + 180
    rotations = {}
    reason = "No grasp points proposed."
    for point in json.loads(positions_json):
        for angle in (heading, reverse):
            if angle not in rotations:
                frame = ctx.tool("robot.grasp_frame", close_heading_deg=angle)
                rotations[angle] = frame["rotation"]
            poses = [
                {"position": {**point, "z": z}, "rotation": rotations[angle]}
                for z in (hover_z, point["z"], lift_z)
            ]
            result = ctx.tool("robot.check_motion_path", poses=poses)
            if result["reachable"]:
                return {
                    "route": "selected",
                    "grasp_point": point,
                    "close_heading_deg": angle,
                    "reason": "",
                }
            reason = result.get("reason") or "No reachable path."
    return {
        "route": "none_reachable",
        "grasp_point": {},
        "close_heading_deg": heading,
        "reason": reason,
    }
