# Compose candidate meshes with support and depth constraints.
from sequence_fit import *


def separate(A, tools):
    # Compute the one-dimensional non-penetration inequalities at common pixels.
    # Apply temporally smooth minimal shifts to entire bodies, preserving rigidity.
    n = len(A[0]["xyz"])
    m = len(A)
    if m == 1:
        return
    pairs = [(i, j) for i in range(m) for j in range(i)]
    L = np.full((n, len(pairs), 2), -1e5)
    Z = np.array([np.median(a["xyz"][:, :, 2], axis=1) for a in A]).T
    for frame in range(4 * (n - 1) + 1):
        t = frame // 4
        u = (frame % 4) * 0.25
        if u and m > 2 and u != 0.5:
            continue

        def at(k):
            X = A[k]["xyz"]
            return X[t] if not u else (1 - u) * X[t] + u * X[t + 1]

        store = {}

        def interval(k):
            if k not in store:
                a = A[k]
                v = at(k)
                f = a["tri"]
                c = a["color"]
                z = raster([(v, f, c)])[2]
                q = v.copy()
                q[:, 2] *= -1
                far = -raster([(q, f, c)])[2]
                kernel = np.ones((3, 3), "uint8")
                store[k] = (cv2.erode(z, kernel), cv2.dilate(far, kernel))
            return store[k]

        for p, (i, j) in enumerate(pairs):
            x, y = [at(k)[:, :2] for k in (i, j)]
            if (x.min(0) > y.max(0)).any() or (y.min(0) > x.max(0)).any():
                continue
            a, b = interval(i)
            c, d = interval(j)
            mask = (
                (abs(a) < 1.0e6)
                & (abs(c) < 1.0e6)
                & (abs(b) < 1.0e6)
                & (abs(d) < 1.0e6)
            )
            if not mask.any():
                continue
            demand = (
                np.array([np.max(b[mask] - c[mask]), np.max(d[mask] - a[mask])]) + 2.4
            )
            L[t, p] = np.maximum(L[t, p], demand)
            if u:
                L[t + 1, p] = np.maximum(L[t + 1, p], demand)
    delta = np.zeros_like(Z)
    constraints = []
    for p, (i, j) in enumerate(pairs):
        active = L[:, p, 0] > -1e4
        idx = np.flatnonzero(active)
        for part in np.split(idx, np.flatnonzero(np.diff(idx) > 4) + 1):
            if not len(part):
                continue
            front = int(np.median(Z[part, i] - Z[part, j]) > 0)
            for pos, k in enumerate([i, j]):
                if tools[k] in ("swing", "reacquire") and tools[[j, i][pos]] == "panel":
                    front = 1 - pos
            a, b = (i, j) if front == 0 else (j, i)
            constraints.append((part, a, b, L[part, p, front]))
    for epoch in range(30):
        delta = 0.985 * smooth(delta, 1.7)
        for part, i, j, gap in constraints:
            change = np.maximum(0, gap + delta[part, i] - delta[part, j])
            f = 0.9 if tools[j] == "panel" else 0.1 if tools[i] == "panel" else 0.5
            delta[part, i] -= change * f
            delta[part, j] += change * (1 - f)
    for k, a in enumerate(A):
        a["xyz"][:, :, 2] += delta[:, k, None]


def finish(name):
    d, t, o, n = inputs(name)
    tools = [m["tool"] for m in read(o / "motion.json")]
    old = read(o / "scene.json") if (o / "scene.json").exists() else []
    A = []
    info = []
    rep = {}
    for k, mode in enumerate(tools):
        candidate = o / f"candidate{k}.npz"
        if candidate.exists():
            A.append(dict(np.load(candidate)))
            info.append(read(candidate.with_suffix(".json")))
        else:
            A.append(dict(np.load(o / f"object{k}.npz")))
            info.append(old[k])
    if "reacquire" in tools and "panel" in tools:
        # The cached scene is centered, the new panel has camera-relative depth.
        z = A[tools.index("panel")]["xyz"][:, :, 2]
        z -= np.median(z)
        body = A[tools.index("reacquire")]["xyz"][:, :, 2]
        body += np.percentile(z, 73) - np.median(body)
    from ground import ground_tracks

    rep["grounded"] = ground_tracks(o, A, tools)
    separate(A, tools)
    for k, a in enumerate(A):
        assert np.isfinite(a["xyz"]).all()
        a["center"] = 0.5 * (a["xyz"].min(1) + a["xyz"].max(1))
        np.savez(o / f"object{k}.npz", **a)
    save(o / "scene.json", info)
    save(o / "depth_report.json", rep)
    Path("assembled").touch()


if __name__ == "__main__":
    finish(next(iter(read("jobs.json"))))
