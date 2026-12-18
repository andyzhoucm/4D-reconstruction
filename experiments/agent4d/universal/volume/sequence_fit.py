"""Fit a persistent body to multiple views in time. SAM 3D provides topology,
MoGe measures tangent planes, RAFT drives relative pose, the MLP fills residuals."""

from measure import *
from compose import yaw_curve
from flexible_tools import neural_smooth, depth_limit
from critic import save
import hashlib


def evidence(d, obs):
    st, ok, rect, M, S = obs
    area = st[:, 4]
    strong = ok & (area >= 0.54 * np.percentile(area[ok], 83))
    n = len(M)
    normal = np.zeros((n, 3))
    z = np.zeros(n)
    sigma = np.zeros(n)
    for i in np.flatnonzero(strong):
        m = cv2.erode((M[i] == 255).astype("uint8"), np.ones((5, 5), "uint8"))
        y, x = np.where(m)
        if len(y) < 15:
            strong[i] = False
            continue
        step = max(1, len(x) // 700)
        x, y = x[::step], y[::step]
        dep = np.load(d / "depth" / f"{i:06}.npy", mmap_mode="r")
        u = dep[y, x].astype(float)
        z[i] = np.median(u) / np.median(dep[::10, ::10]) * 640
        H = np.c_[x - x.mean(), y - y.mean(), np.ones(len(x))]
        D = (u / np.median(u) - 1) * 700
        w = np.ones(len(x))
        for _ in range(4):
            p = np.linalg.lstsq(H * w[:, None], D * w, rcond=None)[0]
            err = abs(H @ p - D)
            w = 1 / np.hypot(1.0, err / (1.0 + np.median(err)))
        normal[i] = unit(np.r_[-p[:2], 1.0])
        sigma[i] = np.median(err)
    if not strong.any():
        raise ValueError("no depth support")
    return (
        strong,
        unit(smooth(interpolate(normal, strong), 1.35)),
        smooth(interpolate(z, strong), 2.0),
        sigma,
    )


def panel_pose(v, obs, N, good, a, initial):
    st, ok, rect, M, S = obs
    n = len(ok)
    # Resolve the orthographic flip ambiguity using the measured surface gradient.
    basis = np.linalg.eigh(np.cov(v.T))[1][:, 0]
    if (initial @ basis) @ N[a] < 0:
        basis = -basis
    V = v[:: max(1, len(v) // 1200)]

    def align(x, y):
        cross = np.cross(x, y)
        s = np.linalg.norm(cross)
        return rot(cross * np.arctan2(s, x @ y) / max(1.0e-7, s))

    idx = a if good[a] else np.flatnonzero(good)[0]
    R0 = align(initial @ basis, N[idx]) @ initial

    def seed(r):
        u = (V @ r.T)[:, :2]
        b, wh = extent(u)
        s = rect[idx, 2:] @ wh / (wh @ wh)
        t = rect[idx, :2] - s * b
        err = (np.max((u * s + t) @ rays, 0) - S[idx]) / s
        return np.mean(abs(err)) + 0.0015 * np.linalg.norm(r - initial), s, t, r

    _, scale, xy, base = min(
        (seed(rot(N[idx] * theta) @ R0) for theta in np.linspace(-np.pi, np.pi, 49)),
        key=lambda q: q[0],
    )
    R = np.tile(base, (n, 1, 1))
    T = np.tile(xy, (n, 1))
    for sign in [-1, 1]:
        for i in range(idx, -1 if sign < 0 else n, sign):
            j = i - sign if i != idx else idx
            guess = align(R[j] @ basis, N[i]) @ R[j]
            if not good[i]:
                R[i] = guess
                continue
            center = rect[i, :2] - extent((V @ guess.T)[:, :2])[0] * scale

            def err(q):
                r = rot(q[:3]) @ guess
                u = (V @ r.T)[:, :2] * scale + center + q[3:] * scale
                return np.r_[
                    (np.max(u @ rays, 0) - S[i]) / scale,
                    0.34 * (r @ basis - N[i]),
                    0.20 * (r - R[j]).ravel(),
                    q[3:] * 0.3,
                ]

            q = least_squares(
                err, np.zeros(5), max_nfev=7, loss="soft_l1", f_scale=0.023
            ).x
            R[i] = rot(q[:3]) @ guess
            T[i] = center + q[3:] * scale
    return ortho(smooth(R, 0.92)), smooth(interpolate(T, good), 0.88), scale


def metric(d, obs, v, f, c, R, T, s, ix, N, thin):
    st, ok, rect, M, S = obs
    values = []
    b = np.linalg.eigh(np.cov(v.T))[1][:, 0]
    for i in ix:
        x = v @ R[i].T * s + np.r_[T[i], 0]
        im, id, z = raster([(x, f, c)])
        m = M[i] == 255
        seen = (id > 0) & m
        overlap = seen.sum() / max(1, ((id > 0) | m).sum())
        if seen.sum() < 10:
            values.append((0, 0, 1))
            continue
        residual = np.abs(frame_rgb(d, i)[seen].astype(float) - im[seen]).mean() / 255.0
        plane = 1 - abs(N[i] @ (R[i] @ b)) if thin else 0.0
        values.append((overlap - 0.39 * residual - 0.20 * plane, overlap, plane))
    values = np.array(values)
    accel = np.linalg.norm(np.diff(R, 2, axis=0), axis=(1, 2))
    return np.mean(values[:, 0]) * 0.68 + np.percentile(
        values[:, 0], 18
    ) * 0.32 - 0.16 * np.mean(accel), values.mean(0)[1:]


def complete_swing(T, good, size):
    # Select the period on held-out visible instants. Keep the measured path
    # when no periodic component survives a comparison with interpolation.
    n = len(T)
    time = np.arange(n)
    ix = time[good]
    if len(ix) < 14 or good.all():
        return T, None
    te = ix[2::5]
    tr = np.setdiff1d(ix, te)

    def solve(period, samples):
        phase = time * 2 * np.pi / period
        A = np.column_stack(
            [
                np.ones(n),
                np.sin(phase),
                np.cos(phase),
                np.sin(2 * phase),
                np.cos(2 * phase),
            ]
        )
        return A @ np.linalg.lstsq(A[samples], T[samples], rcond=None)[0]

    def error(z, j):
        return np.median(np.linalg.norm(z[j] - T[j], axis=1))

    periods = np.geomspace(5.0, max(n * 0.65, 6.0), 380)
    best = min(periods, key=lambda p: error(solve(p, tr), tr))
    val = error(solve(best, tr), te)
    if val > 0.46 * size:
        return T, None
    pred = solve(best, ix)
    u = np.minimum(1, np.min(abs(time[:, None] - ix), axis=1) / 2.0)[:, None]
    lo = T[good].min(0) - 0.48 * size
    hi = T[good].max(0) + 0.48 * size
    path = np.clip(pred + interpolate(T - pred, good), lo, hi)
    return T * (1 - u) + path * u, best


def fit(name, k):
    d, t, o, n = inputs(name)
    mode = read(o / "motion.json")[k]
    tool = mode["tool"]
    obs = observations(np.load(o / "observed.npz"), k)
    st, valid, rect, M, S = obs
    strong, N, z, sigma = evidence(d, obs)
    ids = np.flatnonzero(strong)
    ix = np.unique(ids[np.linspace(0, len(ids) - 1, min(26, len(ids)), dtype=int)])
    results = []
    candidates = []
    for sel, item in enumerate(t[k]["anchors"]):
        p = Path(item["path"]).with_suffix(".mesh.npz")
        if not valid[item["frame"]]:
            continue
        if not p.exists():
            continue
        v, f, c, norm = material(p)
        a = item["frame"]
        fit0 = fit_anchor(v, f, c, frame_rgb(d, a), M[a])
        dims = np.sort(np.ptp(v @ np.linalg.eigh(np.cov(v.T))[1], 0))
        thickness = dims[0] / dims[1]
        track = trajectory(d, obs, v, f, c, a, fit0)
        r, xy, sc = track
        s = np.median(sc[strong])
        choices = [("raft", r, xy, s)]
        if tool == "panel":
            choices.append(("depth_plane", *panel_pose(v, obs, N, strong, a, fit0[1])))
        else:
            locked = np.tile(fit0[1], (n, 1, 1))
            choices.append(
                (
                    "translation",
                    locked,
                    rect[:, :2] - extent((v @ locked[0].T)[:, :2])[0] * s,
                    s,
                )
            )
        if tool == "rotate":
            flow = np.load(o / "motion_flow.npy")[k]
            turn = yaw_curve(st, rect, valid, flow, mode)
            if turn is not None:
                spin = Rotation.from_euler("y", turn - turn[a]).as_matrix() @ r[a]
                center = np.array([extent((v @ ri.T)[:, :2])[0] for ri in spin])
                choices.append(("yaw", spin, rect[:, :2] - s * center, s))
        for label, R, T, scale in choices:
            score, (iou, error) = metric(
                d, obs, v, f, c, R, T, scale, ix, N, tool == "panel"
            )
            if tool == "panel":
                score -= 0.46 * max(thickness - 0.13, 0)
            if label == "translation" and tool == "rotate":
                score -= 0.085
            if label == "translation" and tool == "rigid":
                score += 0.012
            results.append(
                dict(
                    template=sel,
                    solver=label,
                    score=float(score),
                    visible_iou=float(iou),
                    normal_loss=float(error),
                    aspect=float(thickness),
                )
            )
            candidates.append((p, a, v, f, c, norm, R.copy(), T.copy(), scale))
    best = int(np.argmax([r["score"] for r in results]))
    p, a, v, f, c, norm, R, T, s = candidates[best]
    # Constant physical scale. No area-driven collapse on partial occlusion.
    size = np.median(rect[strong, 2:].max(1))
    trusted = strong.copy()
    if tool in ("rigid", "insert", "swing", "rotate"):
        trusted &= np.all(
            rect[:, 2:] > 0.63 * np.percentile(rect[strong, 2:], 66, axis=0), axis=1
        )
        if trusted.sum() < 6:
            trusted = strong
        if (
            tool == "rigid"
            and np.percentile(
                np.linalg.norm(T[trusted] - np.median(T[trusted], 0), axis=1), 82
            )
            < 0.064 * size
        ):
            T[:] = np.median(T[trusted], 0)
            R[:] = ortho(np.median(R[trusted], 0))
        else:
            R = ortho(smooth(interpolate(R, trusted), 1.15))
            T = smooth(interpolate(T, trusted), 0.92)
    # Learn a continuous residual from geometry, trajectory, and reliable silhouette supports.
    u = np.linspace(-1, 1, n)
    V = v[:: max(1, len(v) // 1100)]
    pred = np.array(
        [np.max(((V @ r.T)[:, :2] * s + t0) @ rays, 0) for r, t0 in zip(R, T)]
    )
    offsets = (S - pred) @ rays.T / 12.0
    offsets = np.clip(offsets, -0.09 * size, 0.09 * size)
    features = np.c_[
        u,
        np.sin(u[:, None] * np.arange(1, 6)),
        (T - T.mean(0)) / size,
        R.reshape(n, -1),
        N,
    ]
    measured = interpolate(offsets.copy(), trusted)
    field = neural_smooth(o, k, features, measured, np.flatnonzero(trusted))
    T += smooth(0.50 * measured + 0.50 * field, 1.2) * 0.65
    if tool == "swing":
        from scipy.interpolate import PchipInterpolator

        valid_ix = np.flatnonzero(trusted)
        if len(valid_ix) > 3:
            between = np.arange(valid_ix[0], valid_ix[-1] + 1)
            T[between] = PchipInterpolator(valid_ix, T[trusted])(between)
        T, period = complete_swing(T, trusted, size)
        save(o / f"period{k}.json", dict(period=period, visible=int(trusted.sum())))
    local = v @ R.transpose(0, 2, 1) * s
    depth = z - 640 - np.percentile(local[:, :, 2], 15, axis=1)
    depth = smooth(median_filter(depth, 7), 2.0)
    if tool == "panel":
        # Estimate a stationary pivot by minimizing its world-space displacement.
        B = (R - R.mean(0)).reshape(-1, 3)
        est = np.c_[T, depth]
        pivot = np.linalg.lstsq(B, (est.mean(0) - est).ravel(), rcond=None)[0]
        pivot = np.clip(pivot, v.min(0) * s, v.max(0) * s)
        v0 = R @ pivot
        depth = 0.30 * depth + 0.70 * (np.median(depth + v0[:, 2]) - v0[:, 2])
    if tool == "swing":
        depth = interpolate(depth, trusted)
        depth = smooth(
            np.clip(
                depth,
                np.median(depth[trusted]) - 0.7 * s,
                np.median(depth[trusted]) + 0.7 * s,
            ),
            1.3,
        )
    center = np.c_[T, depth]
    col, seen = fusion(d, obs, v, f, c, norm, R, T, np.full(n, s))
    obj = dict(
        xyz=(local + center[:, None]).astype("f"),
        tri=f,
        color=col,
        R=R,
        center=center,
        visible=trusted,
    )
    meta = dict(
        group=k,
        anchor=a,
        pose=None,
        mode="rigid",
        turn=tool == "rotate",
        parent=-1,
        mesh=str(p),
        raw=str(p).replace(".mesh.npz", ".npz"),
        sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        faces=len(f),
        vertices=len(v),
        anchor_fit=results[best]["visible_iou"],
        measured_vertex_fraction=seen,
    )
    save(
        o / f"competition{k}.json",
        dict(candidates=results, chosen=best, tool=tool, frames=ix.tolist()),
    )
    np.savez(o / f"candidate{k}.npz", **obj)
    save(o / f"candidate{k}.json", meta)
    print(name, k, results[best], flush=True)


if __name__ == "__main__":
    fit(sys.argv[1], int(sys.argv[2]))
