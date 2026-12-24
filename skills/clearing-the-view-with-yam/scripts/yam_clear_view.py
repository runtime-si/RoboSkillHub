# SPDX-License-Identifier: Apache-2.0
"""Take one YAM hand out of the cameras' view before looking again."""

import math
from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    route: str
    pose: dict
    moved_m: float
    still: int


def _refused(reply: dict) -> bool:
    return any(reply.get(k) is False for k in ("completed", "success", "reached", "ok")) or (
        reply.get("outcome") not in (None, "reached")
    )


def run(
    ctx: NodeContext,
    clear_z: float,
    settle_steps: int = 25,
    wait_steps: int = 100,
    still: int = 0,
    patience: int = 4,
    moved_m: float = 0.03,
    open_from: float = 0.98,
) -> Output:
    """Open the jaws unless they are, rise to ``clear_z``, go home and let what the hand left behind settle.

    ``still`` counts the visits in a row on which the arm was home already. Each of them waits
    ``wait_steps``, and after ``patience`` of them waiting is over.
    """
    start = ctx.tool("robot.get_ee_pose")["pose"]
    at = start["position"]
    reading = ctx.tool("robot.get_gripper")
    if reading.get("measured") is not True or reading["position"] < open_from:
        ctx.tool("robot.set_gripper", position=1.0)
    if at["z"] < clear_z:
        above = {"position": {**at, "z": clear_z}, "rotation": start["rotation"]}
        if ctx.tool("robot.check_motion_path", poses=[above])["reachable"]:
            ctx.tool("robot.go_to_pose", pose=above)
    home = ctx.tool("robot.go_home")
    pose = ctx.tool("robot.get_ee_pose")["pose"]
    moved = math.dist([at[k] for k in "xyz"], [pose["position"][k] for k in "xyz"])
    still = 0 if moved > moved_m else still + 1
    ctx.tool("robot.wait_steps", steps=wait_steps if still else settle_steps)
    if _refused(home):
        route = "rejected"
    elif not still:
        route = "cleared"
    else:
        route = "waited" if still <= patience else "already_clear"
    return {"route": route, "pose": pose, "moved_m": moved, "still": still}
