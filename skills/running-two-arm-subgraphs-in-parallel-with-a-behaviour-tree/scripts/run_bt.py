# The tick semantics of Parallel and Sequence, and the SuccessOnAll / SuccessOnOne
# policies, are adapted from py_trees (https://github.com/splintered-reality/py_trees,
# py_trees/composites.py Parallel.tick / Sequence.tick, py_trees/common.py
# ParallelPolicy), BSD-3-Clause, Copyright (c) 2020 Daniel Stonier; the licence is
# skills/running-two-arm-subgraphs-in-parallel-with-a-behaviour-tree/LICENSE.py_trees.
# Kept: a Parallel ticks every child each tick; it fails as soon as one child fails
# (stopping the others), succeeds under SuccessOnAll when all children succeeded and
# under SuccessOnOne when one did (stopping the rest); a Sequence runs its children
# in order and fails on the first failure. The mutex guarding a shared region is
# the pattern of Birobot's dual-arm trees (github.com/Mostafasaad1/Birobot, Apache-2.0,
# bt_trees/collaborative_handover.xml).
# Changed: a leaf is a hub skill run in its own thread with every robot.* call bound
# to its branch's arm (arm_id injected), so "RUNNING" is "the skill's thread is
# alive"; a stop is delivered at the skill's next tool call; py_trees' blackboard is
# replaced by each step's explicit inputs, and the tree is given as data, not built
# from classes.
"""Run one hub skill sequence per arm at once under a behaviour-tree Parallel, with mutexes on shared regions."""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypedDict

try:
    from gap import NodeContext
except ImportError:  # annotation only
    NodeContext = Any

logger = logging.getLogger(__name__)

TICK = 0.02
"""Parallel's tick period [s]: how often it reads its branches' states."""

REGION_TIMEOUT = 30.0
"""How long a step waits for a shared region another arm holds before the tree fails [s]:
a few of the YAM twin's longest single moves (a 0.4 m carry takes ~6 s)."""

POLICIES = ("all", "one")
BOTH_ARMS = {"robot.get_observation", "robot.describe_robot", "robot.wait_steps"}
"""Robot tools that take no arm_id (they read both arms, or wait on the clock); arm_id is not injected."""


class Output(TypedDict):
    route: str
    detail: str
    branch_routes: str
    branch_outputs: str
    first_done: int
    region_waits: int


class _Stopped(BaseException):
    """Raised into a branch's skill at its next tool call when the Parallel stops it;
    BaseException so a skill's ``except Exception`` does not swallow it."""


RUNNERS: dict[str, tuple[Callable[..., Any], set[str] | None]] = {}
"""name -> (run, success exits or None); tests register fake skills here."""


def _skill_roots() -> list[Path]:
    roots = [Path(__file__).resolve().parents[2]]
    for entry in os.environ.get("GAP_SKILLS_PATH", "").split(os.pathsep):
        if entry:
            roots += [Path(entry) / "skills", Path(entry)]
    return roots


def load_skill(name: str) -> tuple[Callable[..., Any], set[str] | None]:
    """A hub skill's canonical ``run`` and its example subgraph's success exits (None = any)."""
    if name in RUNNERS:
        return RUNNERS[name]
    import yaml

    for root in _skill_roots():
        md = root / name / "SKILL.md"
        if not md.is_file():
            continue
        meta = yaml.safe_load(md.read_text().split("---", 2)[1]) or {}
        scripts = (meta.get("gap") or {}).get("canonical_scripts") or []
        if not scripts:
            raise ValueError(f"skill {name} has no canonical script")
        rel = next(iter(scripts[0].values())) if isinstance(scripts[0], dict) else scripts[0]
        mod_name = f"rsh_bt_{name.replace('-', '_')}"
        spec = importlib.util.spec_from_file_location(mod_name, md.parent / rel)
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
        example = md.parent / "examples" / "canonical_subgraph.json"
        success = None
        if example.is_file():
            values = (json.loads(example.read_text()).get("exit") or {}).get("success_values")
            success = set(values) if values else None
        return module.run, success
    raise ValueError(f"no skill named {name} under {[str(r) for r in _skill_roots()]}")


class ArmContext:
    """The node context as one arm sees it: robot.* calls get this branch's arm_id, and a
    stopped branch raises at its next call."""

    def __init__(self, ctx: Any, arm_id: int, stop: threading.Event):
        self._ctx, self.arm_id, self._stop = ctx, int(arm_id), stop

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ctx, name)

    def tool(self, name: str, **kw: Any) -> Any:
        if self._stop.is_set():
            raise _Stopped()
        if name.startswith("robot.") and name not in BOTH_ARMS:
            kw["arm_id"] = self.arm_id
        return self._ctx.tool(name, **kw)


class Regions:
    """One mutex per named shared region (staging area, handover point)."""

    def __init__(self, timeout: float):
        self.timeout = float(timeout)
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()
        self.waits = 0
        self.holder: dict[str, int] = {}

    def acquire(self, region: str, arm: int, stop: threading.Event) -> bool:
        with self._guard:
            lock = self._locks.setdefault(region, threading.Lock())
        if lock.acquire(blocking=False):
            self.holder[region] = arm
            return True
        self.waits += 1
        end = time.monotonic() + self.timeout
        while time.monotonic() < end:
            if stop.is_set():
                raise _Stopped()
            if lock.acquire(timeout=TICK):
                self.holder[region] = arm
                return True
        return False

    def release(self, region: str) -> None:
        self.holder.pop(region, None)
        self._locks[region].release()


class Branch(threading.Thread):
    """A Sequence of hub skills on one arm: RUNNING while alive, then SUCCESS or FAILURE."""

    def __init__(self, index: int, spec: dict, ctx: Any, regions: Regions):
        super().__init__(daemon=True, name=f"bt-arm{spec['arm_id']}")
        self.index, self.arm = index, int(spec["arm_id"])
        self.steps = spec["steps"]
        self.stop = threading.Event()
        self.ctx, self.regions = ArmContext(ctx, self.arm, self.stop), regions
        self.status, self.route, self.why = "RUNNING", "", ""
        self.outputs: list[dict] = []
        self.done_at = 0.0

    def run(self) -> None:
        try:
            for step in self.steps:
                if not self._step(step):
                    self.status = "FAILURE"
                    return
            self.status = "SUCCESS"
        except _Stopped:
            self.status, self.route = "INVALID", self.route or "stopped"
            self.why = self.why or "stopped by the Parallel"
        except Exception as exc:  # a skill that raises fails its branch
            self.status, self.why = "FAILURE", f"{type(exc).__name__}: {exc}"
            self.route = self.route or "raised"
        finally:
            self.done_at = time.monotonic()

    def _step(self, step: dict) -> bool:
        name, region = step["skill"], step.get("region")
        run, success = load_skill(name)
        if region and not self.regions.acquire(region, self.arm, self.stop):
            self.route = "region_timeout"
            self.why = f"arm {self.arm} waited {self.regions.timeout:.0f} s for region {region!r} before {name}"
            return False
        try:
            out = run(self.ctx, **(step.get("inputs") or {}))
        finally:
            if region:
                self.regions.release(region)
        route = str((out or {}).get("route", "")) if isinstance(out, dict) else ""
        self.outputs.append({"skill": name, **(out if isinstance(out, dict) else {})})
        self.route = route
        ok = set(step.get("success") or success or ()) or None
        if ok is not None and route not in ok:
            self.why = f"arm {self.arm}: {name} ended {route!r}"
            return False
        return True


def run(
    ctx: NodeContext,
    branches: str | list[dict[str, Any]],
    policy: str = "all",
    region_timeout: float = REGION_TIMEOUT,
) -> Output:
    """branches (a list, or its JSON): one per arm, ``{"arm_id": 0, "steps": [{"skill": name, "inputs": {...},
    "region": "handover" (optional), "success": [routes] (optional)}, ...]}``. policy: "all"
    (SuccessOnAll) or "one" (SuccessOnOne, the others are stopped)."""
    out: Output = {
        "route": "invalid",
        "detail": "",
        "branch_routes": "[]",
        "branch_outputs": "[]",
        "first_done": -1,
        "region_waits": 0,
    }
    if isinstance(branches, str):
        branches = json.loads(branches)
    arms = [int(b.get("arm_id", -1)) for b in branches or []]
    if policy not in POLICIES:
        out["detail"] = f"policy {policy!r} is not one of {POLICIES}"
        return out
    if len(arms) < 2 or len(set(arms)) != len(arms) or min(arms) < 0:
        out["detail"] = f"needs two or more branches on distinct arms, got arm_ids {arms}"
        return out
    if any(not b.get("steps") for b in branches):
        out["detail"] = "every branch needs at least one step"
        return out
    try:
        for b in branches:
            for s in b["steps"]:
                load_skill(s["skill"])
    except Exception as exc:
        out["detail"] = str(exc)
        return out

    regions = Regions(region_timeout)
    threads = [Branch(i, b, ctx, regions) for i, b in enumerate(branches)]
    for t in threads:
        t.start()
    verdict = ""
    while not verdict:
        time.sleep(TICK)
        states = [t.status for t in threads]
        if "FAILURE" in states:
            verdict = "failed"
        elif policy == "one" and "SUCCESS" in states:
            verdict = "one"
        elif all(s == "SUCCESS" for s in states):
            verdict = "all"
    for t in threads:
        if t.status == "RUNNING":
            t.stop.set()
    for t in threads:
        t.join()

    finished = [t for t in threads if t.status == "SUCCESS"]
    out["first_done"] = min(finished, key=lambda t: t.done_at).arm if finished else -1
    out["branch_routes"] = json.dumps([t.route for t in threads])
    out["branch_outputs"] = json.dumps([t.outputs for t in threads], default=str)
    out["region_waits"] = regions.waits
    if verdict == "failed":
        bad = next(t for t in threads if t.status == "FAILURE")
        out["route"] = "region_timeout" if bad.route == "region_timeout" else "branch_failed"
        out["detail"] = bad.why + "; the other branches were stopped"
    else:
        out["route"] = "all_succeeded" if verdict == "all" else "one_succeeded"
        out["detail"] = ", ".join(f"arm {t.arm}: {t.status.lower()} ({t.route})" for t in threads)
    logger.info(
        "running-two-arm-subgraphs-in-parallel-with-a-behaviour-tree: %s (%s)",
        out["route"],
        out["detail"],
    )
    return out
