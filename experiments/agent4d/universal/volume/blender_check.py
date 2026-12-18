"""Run in Blender background mode against exactly the world vertices used for rendering."""

import bpy, json, numpy as np, sys, hashlib, itertools
from pathlib import Path
from mathutils.bvhtree import BVHTree
from mathutils import Vector

out = Path(sys.argv[-1])
plane = out / "support.json"
vertical = (
    np.array(json.loads(plane.read_text())["camera"])[:, 1] if plane.exists() else None
)
info = json.loads((out / "scene.json").read_text())


def topology(f):
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    _, c = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    return dict(
        boundary_edges=int((c == 1).sum()), nonmanifold_edges=int((c > 2).sum())
    )


X = []
F = []
checks = []
joints = []
skins = []
for k, item in enumerate(info):
    p = out / f"object{k}.npz"
    with np.load(p) as a:
        xyz = a["xyz"]
        f = a["tri"]
        if "articulation" in a:
            w = a["articulation"]
            fixed = f[(w[f] < 0.01).all(1)]
            moving = f[(w[f] > 0.99).all(1)]
            assert len(fixed) > 0 and len(moving) > 0
            skins.append((k, fixed.tolist(), moving.tolist()))
        if "joint_split" in a:
            offset = int(a["joint_split"])
            lower = f[(f < offset).all(1)]
            upper = f[(f >= offset).all(1)] - offset
            assert len(lower) + len(upper) == len(f)
            joints.append((k, offset, lower.tolist(), upper.tolist()))
    assert np.isfinite(xyz).all() and f.min() >= 0 and f.max() < xyz.shape[1]
    X.append(xyz)
    F.append(f.tolist())
    checks.append(
        dict(
            sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            vertices=xyz.shape[1],
            faces=len(f),
            **topology(f),
        )
    )
n = len(X[0])
assert all(len(v) == n for v in X)
pairs = list(itertools.combinations(range(len(X)), 2))


def inside(bvh, point, eps):
    # Use odd/even tests from several directions to avoid grazing an edge.
    votes = 0
    for direction in ((1, 0.281, 0.065), (-0.21, 1, 0.31), (0.18, 0.23, 1)):
        d = Vector(direction).normalized()
        p = Vector(point)
        hits = 0
        for _ in range(32):
            q = bvh.ray_cast(p, d)[0]
            if q is None:
                break
            hits += 1
            p = q + d * eps
        votes += hits % 2
    return votes >= 2


def tree(v, f):
    return BVHTree.FromPolygons(v.tolist(), f, all_triangles=True)


split = out / "cut.json"
if split.exists():
    event = json.loads(split.read_text())
    subject = event["target"]
    slices = event["parts"]
    tri = np.array(F[subject])
    sections = [
        (tri[(tri.min(1) >= i) & (tri.max(1) < j)] - i).tolist() for i, j in slices
    ]
    assert sum(map(len, sections)) == len(tri)


def evaluate(verts, time, intermediate=False):
    boxes = [(v.min(0), v.max(0)) for v in verts]
    cache = {}
    result = []
    for j, k in pairs:
        L, H = boxes[j]
        l, h = boxes[k]
        sep = float(np.linalg.norm(np.maximum(0, np.maximum(L - h, l - H))))
        size = float(min(np.linalg.norm(H - L), np.linalg.norm(h - l)))
        tol = 0.01 * size
        if intermediate and sep > tol:
            continue
        for q in (j, k):
            if q not in cache:
                cache[q] = tree(verts[q], F[q])
        hit = len(cache[j].overlap(cache[k])) if sep == 0 else 0
        buried = False
        separated = False
        if not hit and sep == 0 and vertical is not None:
            aa = verts[j] @ vertical
            bb = verts[k] @ vertical
            separated = aa.max() < bb.min() or bb.max() < aa.min()
        if not hit and sep == 0 and not separated:
            for a, b in [(j, k), (k, j)]:
                lower, upper = boxes[b]
                sample = verts[a][:: max(1, len(verts[a]) // 10)]
                if any(
                    inside(cache[b], v, max(0.0001, size * 1e-5))
                    for v in sample
                    if (lower < v).all() and (v < upper).all()
                ):
                    buried = True
                    break
        gap = None
        if not intermediate:
            gap = (
                0.0
                if hit
                else min(
                    float(cache[b].find_nearest(v)[3])
                    for a, b in ((j, k), (k, j))
                    for v in verts[a][:: max(1, len(verts[a]) // 120)]
                )
            )
        result.append(
            dict(
                pair=[j, k],
                intersections=hit,
                containment=buried,
                sampled_gap=gap,
                near=gap <= tol if gap is not None else None,
            )
        )
    if split.exists() and time > event["first_separated"] - 1:
        p, q = [verts[subject][i:j] for i, j in slices]
        first, second = tree(p, sections[0]), tree(q, sections[1])
        hit = len(first.overlap(second))
        # A positive separating interval is also a certificate against containment.
        u = np.array(event["normal"])
        sep = float((q @ u).min() - (p @ u).max())
        buried = (
            sep <= 0
            and not hit
            and any(
                inside(b, e, 0.0001)
                for b, v in [(first, q), (second, p)]
                for e in v[:: max(1, len(v) // 20)]
            )
        )
        result.append(
            dict(
                pair=[subject, subject],
                pieces=[0, 1],
                intersections=hit,
                containment=buried,
                projected_clearance=sep,
                near=None,
            )
        )
    for index, offset, f0, f1 in joints:
        v = verts[index]
        bottom = tree(v[:offset], f0)
        top = tree(v[offset:], f1)
        hit = len(bottom.overlap(top))
        gap = (
            None
            if intermediate
            else min(
                top.find_nearest(v[i])[3]
                for i in range(0, offset, max(1, offset // 100))
            )
        )
        result.append(
            dict(
                pair=[index, index],
                joint=True,
                intersections=hit,
                containment=False,
                sampled_gap=gap,
                near=None,
            )
        )
    for k, fixed, moving in skins:
        v = verts[k]
        a = tree(v, fixed)
        b = tree(v, moving)
        result.append(
            dict(
                pair=[k, k],
                joint=True,
                intersections=len(a.overlap(b)),
                containment=False,
                near=None,
            )
        )
    return result


def bad(res):
    return any(r["intersections"] or r["containment"] for r in res)


frames = []
sweep = []
tests = 0
for i in range(n):
    verts = [x[i] for x in X]
    res = evaluate(verts, i)
    frames.append(dict(frame=i, pairs=res, collision=bad(res)))
    if i and (pairs or skins or joints):
        # Bounded adaptive substeps, not a proof of continuous collision freedom.
        step = max(
            float(
                np.linalg.norm(x[i] - x[i - 1], axis=1).max()
                / max(1, np.linalg.norm(np.ptp(x[i], axis=0)))
            )
            for x in X
        )
        count = min(4, max(2, int(np.ceil(step / 0.075))))
        for q in range(1, count):
            t = q / count
            between = evaluate(
                [(1 - t) * x[i - 1] + t * x[i] for x in X], i - 1 + t, True
            )
            tests += 1
            if bad(between):
                sweep.append(dict(start=i - 1, t=t, pairs=between))
colliding = sum(r["collision"] for r in frames)
summary = dict(
    version=bpy.app.version_string,
    frame_count=n,
    collision_frames=colliding,
    substeps=tests,
    substep_collisions=len(sweep),
    near_frames=sum(any(p["near"] for p in x["pairs"]) for x in frames),
    topology=checks,
)
summary["screen"] = (
    "flagged"
    if colliding
    or sweep
    or any(v["boundary_edges"] or v["nonmanifold_edges"] for v in checks)
    else "no_detected_intersection"
)
(out / "blender.tmp").write_text(
    json.dumps(dict(summary=summary, frames=frames, substep_hits=sweep))
)
(out / "blender.tmp").replace(out / "blender.json")
print(summary, flush=True)
