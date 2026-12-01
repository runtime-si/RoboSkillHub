"""Crossing tasks (inserting-pauses' generator) executed with random per-arm speed factors 0.6-1.4:
plain time-indexed execution vs TPG vs one arm after the other (CPU).  python -m tests.bundles._tpg_eval"""

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


T = _load(
    "run_tpg",
    "skills/executing-two-arm-plans-with-a-temporal-plan-graph/scripts/run_tpg.py",
)
P = T._spheres_module()
M = P._model()
B = [P._base(M, 0, None), P._base(M, 1, None)]
LIM = np.array([(-2.6, 3.0), (0, 3.6), (0, 3.6), (-1.57, 1.57), (-1.57, 1.57), (-2.0, 2.0)])
rng = np.random.default_rng(0)


def reach(arm):
    while True:
        q = rng.uniform(LIM[:, 0], LIM[:, 1])
        c, _ = P.spheres(q, B[arm], M)
        tip = c[-34:].mean(axis=0)
        if abs(tip[1]) < 0.12 and 0.05 < tip[2] < 0.3 and tip[0] > -0.25 and c[:, 2].min() > 0.0:
            return q


rows = []
for _k in range(30):
    z = np.zeros(6)
    raw = [
        {"times": [0, 1, 2, 3, 4], "joints": [z, 0.5 * q, q, 0.5 * q, z]}
        for q in (reach(0), reach(1))
    ]
    # TPG takes a plan that is collision-free as timed: first inserting-pauses' retiming.
    from gap.testing import FakeContext

    fixed = P.run(FakeContext({}), trajectory_a=raw[0], trajectory_b=raw[1])
    if fixed["route"] == "unresolved":
        rows.append(("unresolved",))
        continue
    plans = [fixed["trajectory_a"], fixed["trajectory_b"]]
    nodes = [T._nodes(p, T.DT) for p in plans]
    cache = {}

    def collide(i, ni, j, nj, nodes=nodes, cache=cache):
        na, nb = (ni, nj) if i == 0 else (nj, ni)
        key = (na, nb)
        if key not in cache:
            cache[key] = P.clearance(nodes[0][na], nodes[1][nb], B[0], B[1], M)
        return cache[key] < T.MARGIN

    if collide(0, 0, 1, 0):
        continue
    try:
        deps = T.build(nodes, collide)
    except RuntimeError:
        rows.append(("end-blocked",))
        continue
    sp = tuple(rng.uniform(0.6, 1.4, 2))
    e_plain, _, c_plain = T.simulate(nodes, deps, sp, ignore_edges=True, collide=collide)
    e_tpg, w_tpg, c_tpg = T.simulate(nodes, deps, sp, collide=collide)
    seq = (len(nodes[0]) - 1) * T.DT / sp[0] + (len(nodes[1]) - 1) * T.DT / sp[1]
    fin = lambda e: max(e) if None not in e else float("inf")  # noqa: E731
    rows.append(
        (sum(len(d) for d in deps), fin(e_plain), c_plain, fin(e_tpg), c_tpg, sum(w_tpg), seq)
    )
ok = [r for r in rows if len(r) > 1]
print(f"unresolved by inserting-pauses (skipped): {sum(r == ('unresolved',) for r in rows)}")
print(f"TPG deadlocks: {sum(not np.isfinite(r[3]) for r in ok)}")
cross = [r for r in ok if r[0] > 0]
print(
    f"tasks {len(rows)}; with cross-arm edges {len(cross)}; end-blocked (one arm ends in the other's way) {len(rows) - len(ok)}"
)
print(
    f"plain execution: collisions in {sum(r[2] > 0 for r in cross)}/{len(cross)} of the crossing tasks"
)
print(
    f"TPG: collisions in {sum(r[4] > 0 for r in cross)}/{len(cross)}; makespan median {np.median([r[3] for r in cross]):.2f} s "
    f"(plain {np.median([r[1] for r in cross]):.2f} s, one-after-the-other {np.median([r[6] for r in cross]):.2f} s); "
    f"wait median {np.median([r[5] for r in cross]):.2f} s"
)
print(f"edges per crossing task: median {np.median([r[0] for r in cross]):.0f}")
