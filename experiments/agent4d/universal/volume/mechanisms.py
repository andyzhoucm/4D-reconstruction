from atlas import *
from critic import save
from flexible_tools import neural_smooth

name = next(iter(read("jobs.json")))
d, t, o, n = inputs(name)
db = np.load(o / "observed.npz")
obs = [observations(db, k) for k in range(len(t))]
mode = read("binding_review.json")["tool"]


def body(v, f, c, p, R=None):
    if R is None:
        R = np.tile(np.eye(3), (n, 1, 1))
    p = np.broadcast_to(p, (n, 3))
    return dict(
        xyz=(np.asarray(v) @ R.transpose(0, 2, 1) + p[:, None]).astype("f"),
        center=p.copy(),
        R=R,
        visible=np.ones(n, bool),
        tri=np.array(f, "i"),
        color=np.broadcast_to(c, (len(v), 3)).astype("f").copy(),
    )


def commit(A, source, albedo=True):
    meta = []
    db2 = {}
    for k, a in enumerate(A):
        assert np.isfinite(a["xyz"]).all()
        np.savez(o / f"object{k}.npz", **a)
        meta.append(
            dict(
                group=k,
                parent=-1,
                anchor=int(np.argmax(obs[min(k, len(obs) - 1)][0][:, 4])),
                mode="rigid",
                source=source[k],
                faces=len(a["tri"]),
                vertices=a["xyz"].shape[1],
            )
        )
        db2[f"color{k}"] = a["color"]
        db2[f"layer{k}"] = np.zeros((len(a["tri"]), 10), "f")
    save(o / "scene.json", meta)
    if albedo:
        np.savez(
            o / "atlas.npz", frames=np.zeros((1, 480, 640, 3), "uint8"), ids=[-1], **db2
        )
        save(
            o / "atlas.json",
            dict(hash=digest(o), material="observed diffuse", source=source),
        )


def mat(axis, val):
    return Rotation.from_euler(axis, val).as_matrix()


def learned(k, x):
    u = np.linspace(-1, 1, n)
    feat = np.c_[x, np.sin(u[:, None] * np.arange(1, 5)), u]
    return 0.85 * smooth(x, 0.82) + 0.15 * neural_smooth(o, k, feat, x, np.arange(n))


def tracks(k):
    st, ok, r, M, S = obs[k]
    ang = np.deg2rad(
        np.array(
            [cv2.minAreaRect(cv2.findNonZero((m == 255).astype("uint8")))[2] for m in M]
        )
    )
    return learned(k, np.c_[r, (ang + np.pi / 4) % (np.pi / 2) - np.pi / 4])


def plate(side, thickness, profile, hole):
    # Outer and inner contour joined by radial strips. Keep the aperture open.
    N = {"polygon4": 4, "polygon6": 6, "circle": 48}.get(profile, 4)
    phi = np.arange(N) * 2 * np.pi / N + (np.pi / 4 if N == 4 else np.pi / 2)
    angles = np.unique(
        np.round(np.r_[phi % (2 * np.pi), np.arange(4) * np.pi / 2 + np.pi / 4], 8)
    )
    xy = np.c_[np.cos(angles), np.sin(angles)]
    outer = side * 0.5 * xy / abs(xy).max(1)[:, None]
    inside = (
        hole
        * 0.5
        * xy
        * (
            np.cos(np.pi / N)
            / np.cos(
                ((angles - phi[0]) % (2 * np.pi))
                - np.pi / N
                - np.floor(((angles - phi[0]) % (2 * np.pi)) / (2 * np.pi / N))
                * 2
                * np.pi
                / N
            )
        )[:, None]
        / np.cos(np.pi / N)
    )
    if N == 4:
        inside = hole * 0.5 * xy / abs(xy).max(1)[:, None]
    m = len(angles)
    F = []
    if profile in ("solid", "unknown"):
        v = np.vstack(
            [np.c_[outer, np.full(m, z)] for z in [-thickness / 2, thickness / 2]]
        )
        for j in range(1, m - 1):
            F.extend([[0, j + 1, j], [m, m + j, m + j + 1]])
        for j in range(m):
            q = (j + 1) % m
            F.extend([[j, q, m + q], [j, m + q, m + j]])
    else:
        v = np.vstack(
            [
                np.c_[p, np.full(m, z)]
                for p, z in [
                    (outer, -thickness / 2),
                    (outer, thickness / 2),
                    (inside, thickness / 2),
                    (inside, -thickness / 2),
                ]
            ]
        )
        for i in range(4):
            for j in range(m):
                a = i * m + j
                b = i * m + (j + 1) % m
                c = (b + m) % (4 * m)
                e = (a + m) % (4 * m)
                F.extend([[a, b, c], [a, c, e]])
    return v, np.array(F)
