"""Shared input and acceptance rules. Only NumPy is required inside Blender."""
import json
from pathlib import Path
import numpy as np


def read_scene(path):
    m = json.loads(Path(path).read_text(encoding="utf8"))
    root = Path(m.get("root", ".")).resolve()
    meshes = {}
    for spec in m["objects"]:
        name = spec["name"]
        if name in meshes:
            raise ValueError(f"Duplicate object {name}")
        with np.load(root / spec["mesh_npz"]) as data:
            v = data[spec.get("vertices_key", "vertices")].astype(np.float32)
            f = data[spec.get("faces_key", "faces")].astype(np.int32)
        if (v.ndim != 2 or f.ndim != 2 or v.shape[1] != 3 or f.shape[1] != 3
                or not len(f) or f.min() < 0 or f.max() >= len(v) or not np.isfinite(v).all()):
            raise ValueError(f"Invalid mesh {name}")
        meshes[name] = v, f
    fixed = set(m["fixed_objects"])
    moving = [n for n in meshes if n not in fixed]
    if not moving or not fixed or not fixed <= meshes.keys():
        raise ValueError("Specify at least one fixed and one moving object")
    if set(m["image"]["target_masks"]) != set(meshes):
        raise ValueError("Provide one visible mask for every object")
    for c in m.get("contacts", []):
        if c["a"] == c["b"] or not {c["a"], c["b"]} <= meshes.keys():
            raise ValueError("Invalid contact pair")
    D = float(np.linalg.norm(np.ptp(meshes[moving[0]][0], axis=0)))
    if not D > 0:
        raise ValueError("Degenerate reference mesh")
    return m, root, meshes, moving, D


def samples(v, f, count, rng):
    tri = v[f]
    area = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1)
    idx = rng.choice(len(f), count, p=area.astype(float)/area.sum(dtype=float))
    u, w = rng.random((2, count, 1))
    u = np.sqrt(u)
    a, b, c = tri[idx].transpose(1, 0, 2)
    return ((1-u)*a + u*((1-w)*b + w*c)).astype(np.float32)


def contact_points(c, mesh, rng):
    # Optional local face IDs restrict contact to an annotated patch on A.
    v, f = mesh
    if "faces_a" in c:
        ids = np.asarray(c["faces_a"], dtype=int)
        if ids.ndim != 1 or not len(ids) or ids.min() < 0 or ids.max() >= len(f):
            raise ValueError("Invalid contact face indices")
        f = f[ids]
    return samples(v, f, c.get("samples", 4096), rng)


def warm_params(m, root, moving):
    init = dict(m.get("initial_params", {}))
    if m.get("warm_start_json"):
        r = json.loads((root / m["warm_start_json"]).read_text(encoding="utf8"))
        params = r.get("params") or (r.get("trace") or [{}])[-1].get("params")
        if not params:
            raise ValueError("No optimized parameters in warm start")
        init.update(params)
    q = np.array([init.get(n, [0]*7) for n in moving], dtype=np.float32)
    if q.shape != (len(moving), 7) or not np.isfinite(q).all():
        raise ValueError("Invalid warm start")
    return q


def passes(m, report, overlaps, contacts, depths):
    cfg = m["gpu"]
    before, after = report["initial_iou"], report["final_iou"]
    return bool(not report["smoke"] and not any(overlaps.values())
                and len(contacts) == len(m.get("contacts", []))
                and all(x["ok"] for x in contacts)
                and max(depths.values(), default=0) <= m.get("max_penetration_over_D", .001)
                and set(after) == set(before) == set(m["image"]["target_masks"])
                and all(iou >= cfg["min_mask_iou"] and iou >= before[n]-cfg["max_mask_drop"]
                        for n, iou in after.items()))
