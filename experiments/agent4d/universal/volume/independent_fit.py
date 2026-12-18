from mechanisms import *
from scipy.optimize import least_squares
from scipy.ndimage import median_filter


def solve(k, V, initial):
    # Match each body's projected support function, with no shared rotation or translation.
    rays = np.stack(
        [np.cos(np.arange(64) * np.pi / 32), np.sin(np.arange(64) * np.pi / 32)]
    )
    masks = obs[k][3]
    centers = tracks(k)
    samples = []
    for i, m in enumerate(masks):
        h = cv2.convexHull(cv2.findNonZero(m))[:, 0]
        samples.append((h @ rays).max(0))
    support = np.array(samples)

    def getR(p):
        return mat("z", p[0]) @ mat("y", p[1]) @ mat("x", p[2])

    p = np.array(initial)
    data = []
    for i in range(n):

        def err(q):
            v = V @ getR(q)[:2].T + q[3:]
            e = (v @ rays).max(0) - support[i]
            return np.r_[
                e, (q[:3] - p[:3]) * [20, 20, 20], (q[:3] - initial) * [4, 9, 10]
            ]

        q = least_squares(
            err, np.r_[p[:3], centers[i, :2]], loss="soft_l1", f_scale=2.5, max_nfev=65
        )
        p = q.x
        data.append(p)
    a = smooth(np.asarray(data), 0.74)
    return np.array([getR(q) for q in a]), a[:, 3:]


def gapz(a, b):
    def dep(X, f, s):
        u = X.copy()
        u[:, :2] = (u[:, :2] - [0, 0]) * 1.5
        u[:, 2] *= s
        return raster([(u, f, np.zeros_like(u))], (960, 720))[2]

    return np.array(
        [
            np.min(dep(x, a["tri"], -1) + dep(y, b["tri"], 1))
            for x, y in zip(a["xyz"], b["xyz"])
        ]
    )


def run():
    kinds = read("profiles.json")["tool"]
    k = kinds.index("solid")
    front, side = sorted(
        [j for j in range(len(t)) if j != k], key=lambda j: -np.median(obs[j][2][:, 2])
    )
    A = [None] * len(t)
    C = []
    for j in (front, side):
        pixels = np.vstack(
            [frame_rgb(d, i)[obs[j][3][i] == 255][::8] for i in range(0, n, 3)]
        )
        C.append(np.percentile(pixels, 40, axis=0))
    a, b = tracks(front), tracks(side)
    scale = float(np.median(a[:, 3] - abs(np.sin(a[:, 4])) * a[:, 2]))
    th = scale * 0.104
    for j, seed in [(front, [a[0, 4], 0.65, 0.07]), (side, [b[0, 4], -1.34, -0.1])]:
        h = scale if j == front else float(np.median(b[:, 3]) * 0.90)
        v, f = plate(h, th, kinds[j], h * 0.65)
        R, xy = solve(j, v, seed)
        col = C[0] if j == front else np.minimum(C[1], C[0] * 1.35)
        A[j] = body(v, f, col, np.c_[xy, np.zeros(n)], R)
    # Depth of an occluded seam is only partially observable. Keep measured XY;
    # establish a nonintersection lower bound, without attracting bodies to it.
    limits = gapz(A[front], A[side])
    depth = np.full(n, scale * 0.43)
    depth = np.maximum(depth, -limits + 1.2)
    depth = np.maximum(depth, smooth(depth, 1.2))
    A[side]["xyz"][:, :, 2] += depth[:, None]
    A[side]["center"][:, 2] = depth
    old = np.load("support_seed.npz")
    v = old["xyz"][0].copy()
    v -= extent(v)[0]
    v *= np.median(tracks(k)[:, 3]) / np.ptp(v, 0)[1]
    f = old["tri"]
    r = tracks(k)
    # Estimate a shared gravity direction from the lower envelope of
    # the two *independent* poses. The floor does not align their normals.
    grid = np.linspace(0, 0.48, 121)

    def slope_cost(g):
        floors = [(A[j]["xyz"] @ np.array([0, 1, g])).max(1) for j in (front, side)]
        return np.median(abs(floors[0] - floors[1]))

    g = min(grid, key=slope_cost)
    Q = mat("x", -np.arctan(g))
    # Contact is unilateral. Optimize observed roll separately and translate only
    # to the first supporting surface under the footprint.
    roll = median_filter(r[:, 4], 3)
    B = Q.T @ mat("z", roll - roll[0])
    V = v @ B.transpose(0, 2, 1)
    P = np.c_[r[:, 0], np.zeros(n), depth * 0.24]

    def ybuf(u, f, s):
        w = (u @ Q.T)[:, [0, 2, 1]].copy()
        w[:, :2] = (w[:, :2] - base[[0, 2]]) * 2 + 320
        w[:, 2] *= s
        return raster([(w, f, np.zeros_like(w))], (640, 640))[2]

    for i in range(n):
        base = np.array([P[i, 0], r[i, 1], P[i, 2]]) @ Q.T
        P[i] = base @ Q
        floor = np.minimum.reduce(
            [ybuf(A[j]["xyz"][i], A[j]["tri"], 1) for j in (front, side)]
        )
        top = ybuf(V[i] + P[i], f, -1)
        P[i] += Q[1] * ((floor + top).min() - 0.55)
    A[k] = body(
        v,
        f,
        np.median(
            np.vstack(
                [frame_rgb(d, i)[obs[k][3][i] == 255][::20] for i in range(0, n, 4)]
            ),
            0,
        ),
        P,
        B,
    )
    rel = (
        Rotation.from_matrix(
            A[front]["R"].transpose(0, 2, 1) @ A[side]["R"]
        ).magnitude()
        * 180
        / np.pi
    )
    print("relative angle", rel.round(1), "support Y", P[:, 1].round(1))
    save(
        o / "independent.json",
        dict(
            gravity_slope=float(g),
            relative_degrees=rel.tolist(),
            observed_y=r[:, 1].tolist(),
            supported_y=P[:, 1].tolist(),
        ),
    )
    src = ["independently fitted perforated panel"] * len(t)
    src[k] = "SAM 3D Objects"
    commit(A, src)


if __name__ == "__main__":
    run()
