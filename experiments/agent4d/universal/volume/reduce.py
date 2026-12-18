"""Build camera-oriented lifelong templates from SAM 3D Objects raw meshes."""

from pathlib import Path
import json, time, os, traceback
import numpy as np
import open3d as o
from scipy.spatial import cKDTree
from agent.geometry import fit, move


def convert(p, dst):
    with np.load(p) as f:
        g = f["g"]
        cam = f["camera"]
        T = fit(g[::10, :3], cam[::10])
        assert np.max(abs(move(g[::10, :3], T) - cam[::10])) < 0.0002
        v = move(f["v"], T)
        faces = f["f"]
    mesh = o.geometry.TriangleMesh(
        o.utility.Vector3dVector(v), o.utility.Vector3iVector(faces)
    )
    comp, count, area = mesh.cluster_connected_triangles()
    area = np.asarray(area)
    mesh.remove_triangles_by_mask(area[np.asarray(comp)] < area.max() * 0.01)
    mesh.remove_unreferenced_vertices()
    mesh = mesh.simplify_quadric_decimation(14000)
    mesh.remove_duplicated_vertices().remove_degenerate_triangles().remove_duplicated_triangles().remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    a = np.asarray(mesh.vertices)
    f = np.asarray(mesh.triangles)
    nv = np.asarray(mesh.vertex_normals)
    assert np.isfinite(a).all() and len(f) > 10
    good = g[:, 3] > 0.08
    if good.sum() < 30:
        good[:] = True
    ds, ids = cKDTree(cam[good]).query(a, k=6)
    w = np.maximum(0.001, g[good, 3][ids]) / (ds + 1e-6)
    c = (g[good, 11:14][ids] * w[:, :, None]).sum(1) / w.sum(1)[:, None]
    c = np.clip(c[:, ::-1] * 255, 0, 255)
    center = (a.min(0) + a.max(0)) / 2
    size = np.ptp(a, axis=0).max()
    np.savez(
        str(dst) + ".tmp.npz",
        v=((a - center) / size).astype("f"),
        f=np.asarray(f, "i"),
        color=c.astype("f"),
        n=nv.astype("f"),
        camera_center=center,
        size=size,
        source=str(p),
    )
    os.replace(str(dst) + ".tmp.npz", dst)
    print("converted", p, len(f), np.round(np.ptp(a, 0) / size, 3), flush=True)


items = json.load(open("inference.json"))["items"]
failed = set()
while True:
    pending = False
    for item in items:
        p = Path(item["path"])
        dst = p.with_suffix(".mesh.npz")
        if dst.exists() or p in failed:
            continue
        if not p.is_file():
            pending = True
            continue
        try:
            convert(p, dst)
        except Exception:
            traceback.print_exc()
            failed.add(p)
    if not pending or Path("INFERENCE").read_text().strip() != "running":
        break
    time.sleep(3)

if pending or failed:
    raise RuntimeError("SAM 3D template bank incomplete")
