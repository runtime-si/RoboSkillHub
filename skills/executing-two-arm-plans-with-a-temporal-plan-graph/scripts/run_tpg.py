# Adapted from APEX-MR (github.com/intelligent-control-lab/APEX-MR at 46a9448, src/tpg.cpp TPG::init and
# TPG::findCollisionDeps, include/tpg.h; MIT, licence in LICENSE.apex-mr): each arm's timed plan becomes a
# chain of nodes (type-1 edges); for every node of one arm, the other arm's earlier nodes are scanned and,
# where they collide and then stop colliding, a type-2 edge says "start this node only after the other arm
# has reached the first node past the collision" (the one_robust variant). Execution then waits only on
# those edges, so each arm runs at its own pace. Changed: Python; collision is the YAM sphere model of
# inserting-pauses-to-resolve-two-arm-conflicts (tools/yam-spheres) at a margin; plans are resampled at
# dt; execution is two threads calling robot.move_to_joints per node; shortcutting and ADG are not ported.
"""Run two arms' timed joint plans asynchronously, each waiting only where its path crosses the other's."""

from __future__ import annotations

import importlib.util
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

logger = logging.getLogger(__name__)

DT = 0.1
"""Plan resampling step [s]: one TPG node per step."""

MARGIN = 0.01
"""Sphere clearance under which two nodes collide [m] (inserting-pauses' margin)."""

WAIT_TIMEOUT = 20.0
"""Longest wait on one dependency edge before giving up [s]."""

ROUTES = ("both_done", "dependency_timeout", "collision_edge_violated", "start_collision")


class Output(TypedDict):
    route: str
    detail: str
    n_nodes: list[int]
    n_edges: int
    edges: list[list[int]]
    waits: list[int]
    wait_s: list[float]
    min_clearance_m: float


def _spheres_module() -> Any:
    rel = Path("inserting-pauses-to-resolve-two-arm-conflicts") / "scripts" / "insert_pauses.py"
    roots = [Path(__file__).resolve().parents[2]]
    roots += [
        Path(p) / "skills" for p in os.environ.get("GAP_SKILLS_PATH", "").split(os.pathsep) if p
    ]
    path = next((r / rel for r in roots if (r / rel).is_file()), None)
    if path is None:
        raise RuntimeError(
            "inserting-pauses-to-resolve-two-arm-conflicts (its YAM sphere model) is needed beside this bundle"
        )
    spec = importlib.util.spec_from_file_location("insert_pauses_for_tpg", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _nodes(traj: dict[str, Any], dt: float) -> np.ndarray:
    t = np.asarray(traj["times"], float)
    q = np.asarray(traj.get("joints") or traj.get("positions"), float)[:, :6]
    if len(t) < 2 or len(t) != len(q) or np.any(np.diff(t) <= 0):
        raise ValueError("a plan needs increasing 'times' (N >= 2) and 'joints' (N x 6)")
    grid = np.arange(t[0], t[-1] + 1e-9, dt)
    if grid[-1] < t[-1] - 1e-9:
        grid = np.r_[grid, t[-1]]
    return np.stack([np.interp(grid, t, q[:, k]) for k in range(6)], axis=1)


def build(nodes: list[np.ndarray], collide) -> list[list[tuple[int, int, int]]]:
    """Type-2 edges per arm: deps[i] = [(node of arm i, other arm, node it must have reached)] (one_robust)."""
    deps: list[list[tuple[int, int, int]]] = [[], []]
    for i in (0, 1):
        j = 1 - i
        start_j = 0
        for ni in range(len(nodes[i])):
            nj, inside = start_j, False
            while nj < len(nodes[j]) and nj < ni:  # the other arm's earlier time steps
                if collide(i, ni, j, nj):
                    inside = True
                elif inside:
                    inside = False
                    deps[i].append((ni, j, nj))
                    start_j = nj
                nj += 1
            if inside:
                if nj >= len(nodes[j]):
                    raise RuntimeError(f"arm {j} ends in arm {i}'s way at node {ni}")
                deps[i].append((ni, j, nj))
                start_j = nj
    return deps


def simulate(nodes, deps, speed=(1.0, 1.0), dt=DT, ignore_edges=False, collide=None, step=0.01):
    """Event simulation: arm k needs dt / speed[k] per node; returns (end times, wait times, collisions seen)."""
    need = [{n: [] for n in range(len(nodes[k]))} for k in (0, 1)]
    for k in (0, 1):
        for n, other, m in deps[k]:
            need[k][n].append((other, m))
    t, idx, rem, waits, coll, ends = (
        0.0,
        [0, 0],
        [dt / speed[0], dt / speed[1]],
        [0.0, 0.0],
        0,
        [None, None],
    )
    while None in ends:
        for k in (0, 1):
            if ends[k] is not None:
                continue
            nxt = idx[k] + 1
            if nxt >= len(nodes[k]):
                ends[k] = t
                continue
            blocked = not ignore_edges and any(
                idx[o] < m and ends[o] is None for o, m in need[k][nxt]
            )
            if blocked:
                waits[k] += step
                continue
            rem[k] -= step
            if rem[k] <= 0:
                idx[k] = nxt
                rem[k] = dt / speed[k]
        if (
            collide is not None
            and ends[0] is None
            and ends[1] is None
            and collide(0, idx[0], 1, idx[1])
        ):
            coll += 1
        t += step
        if t > 600:
            break
    return ends, waits, coll


def run(
    ctx: NodeContext,
    trajectory_a: dict[str, Any],
    trajectory_b: dict[str, Any],
    arm_a: int = 0,
    arm_b: int = 1,
    dt: float = DT,
    margin: float = MARGIN,
    wait_timeout: float = WAIT_TIMEOUT,
    execute: bool = True,
) -> Output:
    sp = _spheres_module()
    model = sp._model()
    bases = [sp._base(model, arm_a, None), sp._base(model, arm_b, None)]
    nodes = [_nodes(trajectory_a, float(dt)), _nodes(trajectory_b, float(dt))]
    cache: dict[tuple[int, int], float] = {}

    def clear(na: int, nb: int) -> float:
        if (na, nb) not in cache:
            cache[(na, nb)] = sp.clearance(nodes[0][na], nodes[1][nb], bases[0], bases[1], model)
        return cache[(na, nb)]

    def collide(i, ni, j, nj) -> bool:
        na, nb = (ni, nj) if i == 0 else (nj, ni)
        return clear(na, nb) < margin

    out: Output = {
        "route": "both_done",
        "detail": "",
        "n_nodes": [len(nodes[0]), len(nodes[1])],
        "n_edges": 0,
        "edges": [],
        "waits": [0, 0],
        "wait_s": [0.0, 0.0],
        "min_clearance_m": 0.0,
    }
    if collide(0, 0, 1, 0):
        out["route"], out["detail"] = (
            "start_collision",
            "the two plans' first configurations already collide",
        )
        return out
    try:
        deps = build(nodes, collide)
    except RuntimeError as exc:
        out["route"], out["detail"] = "dependency_timeout", str(exc)
        return out
    out["edges"] = [[k, n, o, m] for k in (0, 1) for n, o, m in deps[k]]
    out["n_edges"] = len(out["edges"])
    if not execute:
        out["detail"] = f"TPG with {out['n_edges']} cross-arm edges (not executed)"
        return out
    arms = (arm_a, arm_b)
    progress, lock, errors = [0, 0], threading.Lock(), []
    need = [{n: [] for n in range(len(nodes[k]))} for k in (0, 1)]
    for k in (0, 1):
        for n, o, m in deps[k]:
            need[k][n].append((o, m))
    worst = [np.inf]

    def branch(k: int) -> None:
        on = {"arm_id": int(arms[k])} if arms[k] else {}
        for n in range(1, len(nodes[k])):
            t0 = time.monotonic()
            waited = False
            while True:
                with lock:
                    ok = all(progress[o] >= m for o, m in need[k][n])
                if ok:
                    break
                waited = True
                if time.monotonic() - t0 > wait_timeout:
                    errors.append(
                        (
                            "dependency_timeout",
                            f"arm {arms[k]} waited {wait_timeout} s before node {n}",
                        )
                    )
                    return
                time.sleep(0.005)
            if waited:
                out["waits"][k] += 1
                out["wait_s"][k] += time.monotonic() - t0
            with lock:
                other = 1 - k
                c = clear(n, progress[other]) if k == 0 else clear(progress[other], n)
                worst[0] = min(worst[0], c)
            if c < margin:
                errors.append(
                    (
                        "collision_edge_violated",
                        f"arm {arms[k]} node {n} meets the other arm at {c:.3f} m",
                    )
                )
                return
            try:
                ctx.tool(
                    "robot.move_to_joints",
                    joint_config={"positions": [float(v) for v in nodes[k][n]]},
                    **on,
                )
            except Exception as exc:  # a refused move ends this branch
                errors.append(
                    ("dependency_timeout", f"arm {arms[k]} move refused at node {n}: {exc}")
                )
                return
            with lock:
                progress[k] = n

    threads = [threading.Thread(target=branch, args=(k,)) for k in (0, 1)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    out["wait_s"] = [round(v, 3) for v in out["wait_s"]]
    out["min_clearance_m"] = round(float(worst[0]), 4) if np.isfinite(worst[0]) else 0.0
    if errors:
        out["route"], out["detail"] = errors[0]
        return out
    out["detail"] = f"both arms finished; {out['n_edges']} cross-arm edges, waits {out['waits']}"
    return out
