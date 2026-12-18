"""Use the selected SAM3D mesh directly. No hole fills, surface replacement or remeshing."""

from atlas import *
from critic import save
from flexible_tools import neural_smooth


def build(name):
    d, t, o, n = inputs(name)
    choice = read(o / "selected_mesh.json")
    raw = choice["source"]
    a = np.load(o / "source_lod.npz")
    v = a["v"].astype(float)
    f = a["f"]
    assert str(a["source"]) == raw["path"]
    if raw.get("undo"):
        v = v @ Rotation.from_euler("z", raw["undo"], degrees=True).as_matrix().T
    v -= extent(v)[0]
    st, ok, r, M, S = observations(np.load(o / "observed.npz"), 0)
    ids = np.where(ok & (st[:, 4] > 0.65 * np.percentile(st[ok, 4], 90)))[0]
    size = np.median(r[ids, 2:4], 0)
    v *= np.dot(size, np.ptp(v, 0)[:2]) / np.sum(np.ptp(v, 0)[:2] ** 2)
    scene = dict(
        group=0,
        anchor=raw["frame"],
        mode="rigid",
        pose=None,
        turn=False,
        parent=-1,
        mesh=str((o / "source_lod.npz").resolve()),
        raw=raw["path"],
        sha256=hashlib.sha256((o / "source_lod.npz").read_bytes()).hexdigest(),
        faces=len(f),
        vertices=len(v),
    )
    save(o / "scene.json", [scene])
    report = dict(
        tool=choice["tool"],
        source=raw["path"],
        raw_faces=int(a["raw_faces"]),
        area_kept=float(a["area_retention"]),
        normalized_distances=a["distance"].tolist(),
        distance_quantiles=[0.5, 0.99, 0.999, 1.0],
        lod_faces=len(f),
    )
    save(o / "fidelity.json", report)
    mode = read("selected.json")["tool"]
    if mode == "unwrap":
        from wrap_fit import run

        body = dict(
            xyz=v[None].astype("f"),
            tri=f,
            color=np.full_like(v, 180, dtype="f"),
            visible=ok,
        )
        run(name, body)
        return
    if mode != "spring":
        raise ValueError(mode)
    # Dense masks describe the envelope, not the occupancy of a wire surface.
    # Use only their measured extent and center. Anchor-relative scale has one DOF.
    u = np.linspace(-1, 1, n)
    features = np.c_[
        u, np.sin(u[:, None] * np.arange(1, 5)), r[:, 0] / size[0], r[:, 2] / size[0]
    ]
    observed = np.c_[r[:, :2], r[:, 3]]
    y = neural_smooth(o, 0, features, observed, ids)
    path = smooth(observed, 0.75) * 0.75 + y * 0.25
    gain = np.clip(path[:, 2] / r[raw["frame"], 3], 0.90, 1.10)
    anchor = raw["frame"]
    gain /= gain[anchor]
    center = np.c_[path[:, :2], np.zeros(n)]
    xyz = np.broadcast_to(v, (n, *v.shape)).copy()
    xyz[:, :, 1] *= gain[:, None]
    xyz += center[:, None]
    # Extract the neutral reflective material from the brightest unsaturated highlights.
    colors = []
    for i in ids[:: max(1, len(ids) // 9)]:
        b = frame_rgb(d, i)[M[i] == 255].astype(float)
        good = b[np.ptp(b, 1) < 0.20 * b.mean(1)]
        if len(good) > 10:
            colors.extend(good)
    albedo = np.median(colors, axis=0) if len(colors) > 10 else np.full(3, 142)
    color = np.tile(albedo, (len(v), 1)).astype("f")
    np.savez(
        o / "object0.npz",
        xyz=xyz.astype("f"),
        tri=f,
        color=color,
        center=center,
        R=np.tile(np.eye(3), (n, 1, 1)),
        visible=ok,
    )
    np.savez(
        o / "atlas.npz",
        color0=color,
        layer0=np.zeros((len(f), 10), "f"),
        frames=np.zeros((1, 480, 640, 3), "uint8"),
        ids=[-1],
    )
    save(
        o / "atlas.json",
        dict(
            hash=digest(o),
            material="reflective",
            gain=gain.tolist(),
            albedo=albedo.tolist(),
        ),
    )
    print("scale bounds", gain.min(), gain.max(), albedo)


if __name__ == "__main__":
    build(next(iter(read("jobs.json"))))
