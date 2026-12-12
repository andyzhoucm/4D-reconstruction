"""Run once in Blender, using the actual optimized full-resolution arrays."""
import argparse
import itertools
import json
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim3_common import read_scene, samples, contact_points, passes


def inside(tree, point, eps):
    # Majority parity on closed meshes. Avoid double-counting a shared edge.
    votes = 0
    for direction in ((1, .217, .313), (-.427, 1, .071), (.117, -.523, 1)):
        ray = Vector(direction).normalized()
        origin = Vector(point)
        for count in range(512):
            hit = tree.ray_cast(origin, ray)[0]
            if hit is None:
                votes += count % 2
                break
            origin = hit + eps*ray
        else:
            raise RuntimeError("Ray parity did not converge")
    return votes >= 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    m, root, source, moving, D = read_scene(args.manifest)
    out = root/m["output_dir"]
    if args.smoke:
        out = out.with_name(out.name+"_smoke")
    report = json.loads((out/"candidate.json").read_text())
    if report["manifest"] != m or report["smoke"] != args.smoke:
        raise ValueError("Candidate/config mismatch")
    rng = np.random.default_rng(m.get("seed", 42)+1)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    meshes, trees, points = {}, {}, {}
    with np.load(out/"optimized_meshes.npz") as data:
        for n, (v0, f0) in source.items():
            v, f = data[n+"_vertices"], data[n+"_faces"]
            tr = report["transforms"][n]
            expected = tr["uniform_scale"]*(v0 @ np.asarray(tr["rotation_column"]).T)+tr["translation"]
            if (not np.array_equal(f, f0) or not np.isfinite(v).all()
                    or not np.allclose(v, expected, atol=2e-5*D, rtol=2e-5)
                    or (n not in moving and not np.allclose(v, v0))):
                raise ValueError(f"Unexpected geometry for {n}")
            mesh = bpy.data.meshes.new(n)
            mesh.from_pydata(v.tolist(), [], f.tolist())
            mesh.update()
            obj = bpy.data.objects.new(n, mesh)
            bpy.context.collection.objects.link(obj)
            meshes[n] = v, f
            trees[n] = BVHTree.FromPolygons(v.tolist(), f.tolist(), all_triangles=True)
            points[n] = samples(v, f, m.get("validation_samples", 5000), rng)
    overlaps, depths, contacts = {}, {}, []
    for a, b in itertools.combinations(meshes, 2):
        overlaps[a+"__"+b] = len(trees[a].overlap(trees[b]))
    for a, b in itertools.permutations(meshes, 2):
        if report["fields"][b] != "signed":
            continue
        maximum = 0.
        for p in points[a]:
            d = trees[b].find_nearest(Vector(p))[3]
            if d > maximum and inside(trees[b], p, 1e-6*D):
                maximum = d
        depths[a+"__"+b] = maximum/D
    for c in m.get("contacts", []):
        a, b = c["a"], c["b"]
        patch = contact_points(c, meshes[a], rng)
        distances = sorted(trees[b].find_nearest(Vector(p))[3] for p in patch)
        k = max(1, round(len(patch)*c.get("fraction", .01)))
        gap = float(np.mean(distances[:k]))
        contacts.append(dict(a=a, b=b, gap=gap, ok=abs(gap-c.get("target", 0)) <= c["tolerance"]))
    unknown = [n for n in meshes if report["fields"][n] != "signed"]
    ok = passes(m, report, overlaps, contacts, depths) and not unknown
    report.update(status="accepted" if ok else "rejected", accepted=ok,
                  triangle_overlap_pairs=overlaps, contacts=contacts,
                  sampled_depth_over_D=depths, unchecked_interiors=unknown)
    bpy.ops.wm.save_as_mainfile(filepath=str(out/"optimized_scene.blend"))
    (out/"optimization_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("status", "triangle_overlap_pairs", "contacts",
                                            "unchecked_interiors", "final_iou")}), flush=True)
    if not ok and not args.smoke:
        raise RuntimeError("Rejected candidate. See optimization_report.json")


if __name__ == "__main__":
    main()
