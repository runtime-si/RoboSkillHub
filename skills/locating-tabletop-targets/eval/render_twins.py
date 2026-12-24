# SPDX-License-Identifier: Apache-2.0
"""Save what the cameras of captured YAM twins see at seeded starts, and where everything truly is.

    python render_twins.py --core CORE --runs RUNS --out OUT --instances train/0-19 holdout/0-9

``CORE`` is the simulator core the twins were captured with. It is not in this repository.

One ``.npz`` for each start holds both overhead cameras as the twin renders them, the native
1280 x 800 frame of ``top`` (from which ``station_depth`` builds the station's own depth), and
points sampled on every loose object's visible surface. Only ``measure.py`` reads those points.

``--state`` moves the target first, as a finished or a failed placement would: ``inside`` lets it
fall from 2 cm over the container's rim, ``rim`` from over the wall, ``beside`` stands it against the
outside, ``table`` lays it down 20 cm away, a round one turned over at random. ``empty`` takes the target and the container's
contents out of the scene, and ``other`` drops something else in instead.

``--ends`` takes the poses in which gap_eval's trials ended, from their ``trial.json`` files, instead.
"""

import argparse
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SCENES = {
    "apple": "d75c01d840514afb",
    "apple-2": "7956365cfc984db2",
    "banana-in": "480938e03d0345b8",
    "banana-out": "bfeb928db5694667",
    "pen": "5607de7ed79248d7",
    "ring": "37313f84a9df4a18",
}
TARGET = {
    "apple": ("red_apple", "ceramic_bowl"),
    "apple-2": ("red_apple", "ceramic_bowl"),
    "banana-in": ("banana", "ceramic_bowl"),
    "banana-out": ("banana", "ceramic_bowl"),
    "pen": ("dark_marker", "ceramic_bowl"),
    "ring": ("orange_ring", "red_box"),
}
STATES = ("start", "inside", "rim", "beside", "table", "empty", "other")
NATIVE = (1280, 800)


def surface(bench, body, rng, count=6000):
    """Points on the visible geoms of one free body, spread by area, in the world."""
    import mujoco as mj

    m, d = bench.model, bench.data
    shape, points, areas = mj.mjtGeom, [], []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != body or m.geom_rgba[g, 3] == 0 or m.geom_group[g] > 2:
            continue
        kind, size = m.geom_type[g], m.geom_size[g]
        if kind == shape.mjGEOM_MESH:
            mesh = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mesh] :][: m.mesh_vertnum[mesh]]
            f = m.mesh_face[m.mesh_faceadr[mesh] :][: m.mesh_facenum[mesh]]
            a, b, c = (v[f[:, i]] for i in range(3))
            area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
            pick = rng.choice(len(f), count, p=area / area.sum())
            s, t = rng.random((2, count, 1))
            s, t = np.where(s + t > 1, 1 - s, s), np.where(s + t > 1, 1 - t, t)
            local, total = a[pick] + s * (b - a)[pick] + t * (c - a)[pick], area.sum()
        elif kind == shape.mjGEOM_BOX:
            local = rng.uniform(-1, 1, (count, 3))
            local[np.arange(count), rng.integers(0, 3, count)] = rng.choice([-1, 1], count)
            local, total = (
                local * size,
                8 * (size[0] * size[1] + size[1] * size[2] + size[0] * size[2]),
            )
        elif kind in (shape.mjGEOM_CYLINDER, shape.mjGEOM_CAPSULE):
            turn, along = rng.uniform(0, 2 * math.pi, count), rng.uniform(-1, 1, count)
            local = np.c_[size[0] * np.cos(turn), size[0] * np.sin(turn), size[1] * along]
            total = 4 * math.pi * size[0] * size[1]
        else:
            local = rng.normal(size=(count, 3))
            local = (
                local
                / np.linalg.norm(local, axis=1)[:, None]
                * size[
                    [
                        0,
                        1 if kind == shape.mjGEOM_ELLIPSOID else 0,
                        2 if kind == shape.mjGEOM_ELLIPSOID else 0,
                    ]
                ]
            )
            total = 4 * math.pi * size[0] ** 2
        points.append(local @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
        areas.append(total)
    if not points:
        return None
    share = np.maximum(np.asarray(areas) / sum(areas) * count, 150).astype(int)
    return np.concatenate([p[: min(n, count)] for p, n in zip(points, share, strict=True)])


def arrange(bench, name, state, rng, end=None):
    """Move the target, let everything come to rest, and say what then touches what."""
    import mujoco as mj

    m, d = bench.model, bench.data
    target, container = TARGET[name]
    index = {b: mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, b) for b in bench.objects}
    cloud = {b: surface(bench, i, rng) for b, i in index.items() if not b.endswith("_trim")}
    bowl = cloud[container]
    middle, half = (bowl.max(0) + bowl.min(0))[:2] / 2, np.ptp(bowl, axis=0)[:2] / 2
    rim, table = bowl[:, 2].max(), 0.0

    def move(body, xy, low, turn=None):
        at = m.jnt_qposadr[m.body_jntadr[index[body]]]
        quat = d.qpos[at + 3 : at + 7].copy()
        if turn is not None:
            mj.mju_mulQuat(quat, turn, d.qpos[at + 3 : at + 7].copy())
        local = (cloud[body] - d.xpos[index[body]]) @ d.xmat[index[body]].reshape(3, 3)
        now = np.zeros(9)
        mj.mju_quat2Mat(now, quat)
        local = local @ now.reshape(3, 3).T
        spot = (local.max(0) + local.min(0)) / 2
        d.qpos[at : at + 3] = [xy[0] - spot[0], xy[1] - spot[1], low - local[:, 2].min()]
        d.qpos[at + 3 : at + 7] = quat
        v = m.jnt_dofadr[m.body_jntadr[index[body]]]
        d.qvel[v : v + 6] = 0
        return np.ptp(local, axis=0)[:2] / 2

    def turned(tilt):
        yaw, lean, way = (
            rng.uniform(0, 2 * math.pi),
            rng.uniform(0, tilt),
            rng.uniform(0, 2 * math.pi),
        )
        a, b, q = np.zeros(4), np.zeros(4), np.zeros(4)
        mj.mju_axisAngle2Quat(a, np.array([0.0, 0, 1]), yaw)
        mj.mju_axisAngle2Quat(b, np.array([math.cos(way), math.sin(way), 0]), lean)
        mj.mju_mulQuat(q, b, a)
        return q

    inside = [
        b
        for b in cloud
        if b not in (target, container)
        and np.abs((cloud[b].max(0) + cloud[b].min(0))[:2] / 2 - middle).max() < half.min()
    ]
    way = rng.uniform(0, 2 * math.pi)
    way = np.array([math.cos(way), math.sin(way)])
    if end:
        for body, pose in end.items():
            at = m.jnt_qposadr[m.body_jntadr[index[body]]]
            d.qpos[at : at + 7] = [*pose["position"], *pose["wxyz"]]
    elif state in ("inside", "rim"):
        off = rng.uniform(-0.015, 0.015, 2) if state == "inside" else way * half.min() * 0.97
        move(target, middle + off, rim + 0.02, turned(0.35))
    elif state in ("beside", "table"):
        # Flat: its thinnest direction up. The capture may have it leaning.
        axes = np.linalg.eigh(np.cov(cloud[target].T))[1]
        axes[:, 0] *= np.sign(axes[2, 0]) or 1
        cross, flat = np.cross(axes[:, 0], [0, 0, 1.0]), np.zeros(4)
        angle = math.acos(np.clip(axes[2, 0], -1, 1))
        mj.mju_axisAngle2Quat(flat, cross / max(np.linalg.norm(cross), 1e-9), angle)
        turn = np.zeros(4)
        mj.mju_mulQuat(turn, turned(math.pi if target == "red_apple" else 0), flat)
        size = move(target, middle, table + 0.003, turn)
        reach = np.abs(way) @ size + (half.min() + 0.004 if state == "beside" else 0.2)
        # Towards the open middle of the table, away from the hands.
        way = np.array([-abs(way[0]), abs(way[1])])
        spot = middle + way * reach
        move(target, spot, table + 0.003)
    else:
        others = [
            b
            for b in cloud
            if b not in (target, container, *inside) and "wire" not in b and "tag" not in b
        ]
        for k, body in enumerate([target, *inside]):
            # Out of every view, and touching nothing on its way down.
            m.geom_contype[m.geom_bodyid == index[body]] = 0
            m.geom_conaffinity[m.geom_bodyid == index[body]] = 0
            move(body, np.array([3.0 + k, 3.0]), 0.5)
        if state == "other":
            for k, body in enumerate(rng.permutation([b for b in others if b != "red_box"])[:2]):
                move(
                    body, middle + rng.uniform(-0.02, 0.02, 2), rim + 0.02 + 0.12 * k, turned(0.35)
                )
    mj.mj_forward(m, d)
    bench.advance(round((0.2 if end else 3) * bench.hz))
    touch = {
        tuple(sorted((m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]))) for c in d.contact[: d.ncon]
    }
    back = {i: b for b, i in index.items()}
    touching = sorted(
        {
            back.get(b if a == index[target] else a, "table")
            for a, b in touch
            if index[target] in (a, b)
        }
    )
    # In when its middle lies over the opening and only the container or what is in it holds it up. One
    # jammed through a thin floor, as a ring on its edge can be, touches the table.
    now, bowl = surface(bench, index[target], rng), surface(bench, index[container], rng)
    middle, half = (bowl.max(0) + bowl.min(0))[:2] / 2, np.ptp(bowl, axis=0)[:2] / 2
    off = np.abs((now.max(0) + now.min(0))[:2] / 2 - middle) / half
    far = np.abs(now[:, :2] - middle) / half
    if container == "ceramic_bowl":
        off, far = np.hypot(*off), np.hypot(*far.T)
    past = float((far.reshape(len(now), -1).max(1) > 1).mean())
    held = bool(touching) and "table" not in touching
    where = "gone" if state in ("empty", "other") else "in" if held and np.max(off) < 1 else "out"
    return {
        "touching": touching,
        "where": where,
        "beyond": round(past, 3),
        "low_under_rim": round(float(bowl[:, 2].max() - now[:, 2].min()), 4),
        "speed": round(float(np.abs(d.qvel).max()), 3) if where != "gone" else 0,
    }


def one(job):
    core, runs, out, name, instance, state, ends = job
    tag = "" if state == "start" else f"{state}-"
    target = Path(out) / name / (tag + instance.replace("/", "-") + ".npz")
    if target.is_file():
        return f"{target.name} kept"
    end = None
    if ends:
        trial = (
            Path(ends) / name / "layout-robot-jaw15N" / instance.replace("/", "-") / "trial.json"
        )
        end = json.loads(trial.read_text())["end"] if trial.is_file() else None
        if not end:
            return f"{name} {instance} no end pose"
    sys.path.insert(0, core)
    import mujoco as mj
    from simulation.mujoco.marvin import captured_layout
    from simulation.mujoco.marvin.marvin_sensors import model_intrinsics
    from simulation.mujoco.yam.captured_worker import Bench
    from viper.jobs.sides import JobSim

    version = Path(runs) / SCENES[name] / "versions/v0001"
    scene = json.loads((version / "twin/scene.json").read_text())
    scene["layout_randomization"] = captured_layout.resolve(None, default=True)
    bench = Bench(scene)
    bench.set_goal(json.loads((version / "task.json").read_text())["goal"])
    entry = JobSim._entry(SimpleNamespace(_seed=0), instance, {}, version / "twin")
    start = bench.start(entry)
    bench.reset(start, entry["seed"])
    bench.model.vis.global_.offwidth, bench.model.vis.global_.offheight = NATIVE
    row = {"layout": json.dumps(start.get("layout") or {}, default=str), "seed": entry["seed"]}
    if state != "start":
        # The same instance gets its own draw in every state.
        rng = np.random.default_rng([entry["seed"], (*STATES, "end").index(state)])
        try:
            row["state"] = json.dumps({"state": state, **arrange(bench, name, state, rng, end)})
        except RuntimeError as error:
            return f"{name} {instance} {state} left out: {error}"
    names = [n for n in bench.cameras if "wrist" not in n]
    for cam in names:
        frame = bench._camera_frame(cam)
        for key in ("rgb", "depth"):
            row[f"{cam}.{key}"] = frame[key]
        row[f"{cam}.intrinsics"] = np.asarray(frame["intrinsics"])
        row[f"{cam}.pose"] = json.dumps(frame["pose"])
        row[f"{cam}.transform"] = bench._camera_transform(cam)
    small, bench.sizes["top"] = bench.sizes["top"], NATIVE
    row["native.rgb"], row["native.depth"] = bench._render("top"), bench._render("top", True)
    bench.sizes["top"] = small
    row["native.intrinsics"] = np.asarray(model_intrinsics(bench.model, "top", NATIVE))
    rng = np.random.default_rng(0)
    for body in bench.objects:
        index = mj.mj_name2id(bench.model, mj.mjtObj.mjOBJ_BODY, body)
        points = None if body.endswith("_trim") else surface(bench, index, rng)
        if points is not None:
            row[f"truth.{body}"] = points.astype(np.float32)
            pose = np.r_[bench.data.xpos[index], bench.data.xquat[index]]
            row[f"pose.{body}"] = pose
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **row)
    return f"{name} {instance} {row.get('state', state)}"


def spread(texts):
    for text in texts:
        split, span = text.split("/")
        first, _, last = span.partition("-")
        yield from (f"{split}/{i}" for i in range(int(first), int(last or first) + 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", required=True)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--scenes", nargs="+", default=list(SCENES))
    parser.add_argument("--instances", nargs="+", default=["train/0-19"])
    parser.add_argument("--state", nargs="+", choices=STATES, default=["start"])
    parser.add_argument("--ends", help="folder of gap_eval results")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    jobs = [
        (args.core, args.runs, args.out, scene, instance, state, args.ends)
        for scene in args.scenes
        for state in (["end"] if args.ends else args.state)
        for instance in spread(args.instances)
    ]
    with Pool(args.jobs, maxtasksperchild=4) as pool:
        for line in pool.imap_unordered(one, jobs):
            print(line, flush=True)
