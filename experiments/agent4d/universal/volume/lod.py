"""Keep original SAM3D surfaces. Collapse edges only for playback, compare with raw before use."""

import numpy as np, open3d as o3, json, sys
from pathlib import Path
from agent.geometry import fit, move


def high(p, dst, budget):
    a = np.load(p)
    g = a["g"]
    cam = a["camera"]
    v = move(a["v"], fit(g[::10, :3], cam[::10]))
    v = (v - 0.5 * (v.min(0) + v.max(0))) / np.ptp(v, 0).max()
    m = o3.geometry.TriangleMesh(
        o3.utility.Vector3dVector(v), o3.utility.Vector3iVector(a["f"])
    )
    comp, nums, area = m.cluster_connected_triangles()
    print("components", len(nums), sorted(nums, reverse=True)[:20], flush=True)
    # Keep thin disconnected surfaces. Discard only tiny, isolated fragments.
    a0 = np.array(area)
    keep = a0 >= a0.sum() * 1e-5
    m.remove_triangles_by_mask(~keep[np.array(comp)])
    m.remove_unreferenced_vertices()
    reference = o3.t.geometry.RaycastingScene()
    reference.add_triangles(o3.t.geometry.TriangleMesh.from_legacy(m))
    for size in (budget, 2 * budget, 4 * budget):
        r = m.simplify_quadric_decimation(size)
        r.remove_duplicated_vertices().remove_degenerate_triangles().remove_duplicated_triangles().remove_unreferenced_vertices()
        scene = o3.t.geometry.RaycastingScene()
        scene.add_triangles(o3.t.geometry.TriangleMesh.from_legacy(r))

        def dist(tree, mesh):
            pts = np.asarray(mesh.sample_points_uniformly(90000).points).astype("f")
            return np.percentile(
                tree.compute_distance(pts).numpy(), [50, 99, 99.9, 100]
            )

        ab = dist(scene, m)
        ba = dist(reference, r)
        print(size, ab, ba, flush=True)
        if max(ab[2], ba[2]) < 0.0018 and max(ab[3], ba[3]) < 0.008:
            break
    assert max(ab[2], ba[2]) < 0.003
    np.savez(
        dst,
        v=np.asarray(r.vertices).astype("f"),
        f=np.asarray(r.triangles).astype("i"),
        source=str(p),
        raw_faces=len(a["f"]),
        distance=np.stack([ab, ba]),
        area_retention=a0[keep].sum() / a0.sum(),
    )


if __name__ == "__main__":
    high(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
