"""Bidirectional object pose fitting and view-dependent sampling on a fixed SAM3D mesh."""

from common import *
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

A = np.arange(24) * np.pi / 12
rays = np.array([np.cos(A), np.sin(A)])


def observations(db, j):
    stats = db[f"stats{j}"]
    n = len(stats)
    x, y, w, h, area, dep = stats.T
    valid = (area > max(12, np.percentile(area, 95) * 0.065)) & (w > 2) & (h > 2)
    if not valid.any():
        valid = area > 0
    rect = interpolate(np.array([x + w * 0.5, y + h * 0.5, w, h]).T.copy(), valid)
    masks = []
    support = []
    for i in range(n):
        im = np.zeros((480, 640), "uint8")
        if valid[i]:
            a, b, l, r = map(int, stats[i, :4])
            im[b : b + r, a : a + l] = cv2.imdecode(db[f"m{j}_{i}"], 0)
            hull = cv2.convexHull(cv2.findNonZero(im)).reshape(-1, 2)
            support.append((hull @ rays).max(0))
        else:
            support.append(np.zeros(rays.shape[1]))
        masks.append(im)
    return stats, valid, rect, masks, np.array(support)


def fit_anchor(v, f, c, im, m):
    x, y, w, h = cv2.boundingRect(m)
    center = np.array([x + (w - 1) / 2, y + (h - 1) / 2])

    # Align the camera-space template under the same orthographic inspection model.
    def evaluate(R):
        u = v @ R.T
        b, size = extent(u[:, :2])
        s = np.array([w, h]) @ size / (size @ size)
        p = center - b * s
        z = u * s + np.r_[p, 0.0]
        rend, ids, _ = raster([(z, f, c)])
        a = ids > 0
        common = (m > 0) & a
        iou = common.sum() / max(1, (a | (m > 0)).sum())
        good = (m == 255) & a
        err = (
            np.abs(rend[good].astype(float) - im[good]).mean() / 255
            if good.any()
            else 1.0
        )
        return float(iou - 0.44 * err), p, s, iou

    best = None
    for v0 in [np.zeros(3), np.array([0, np.pi, 0])]:
        R = rot(v0)
        trial = evaluate(R)
        if best is None or trial[0] > best[0][0]:
            best = (trial, R)
    for step in [0.15, 0.07]:
        base = best[1]
        for dr in np.vstack([np.eye(3), -np.eye(3)]):
            R = rot(dr * step) @ base
            trial = evaluate(R)
            if trial[0] > best[0][0]:
                best = (trial, R)
    return best


def flow_step(prev, now, mesh, R, t, s, m0, m1, rect, d):
    v, f, c = mesh
    p = (v @ R.T) * s + np.r_[t, 0.0]
    _, _, z = raster([(p, f, c)])
    y, x = np.where((m0 == 255) & np.isfinite(z))
    if len(x) < 12:
        return np.zeros(3), rect[now, :2] - rect[prev, :2]
    stride = max(1, len(x) // 650)
    x = x[::stride]
    y = y[::stride]
    flow = np.load(d / "flow" / f"{min(prev, now):04}.npy", mmap_mode="r")
    k = int(now < prev)
    obs = flow[k, y, x].astype(float)
    tx, ty = np.rint(np.stack((x, y), 1) + obs).astype(int).T
    tx = tx.clip(0, 639)
    ty = ty.clip(0, 479)
    ok = (m1[ty, tx] > 0) & (np.linalg.norm(flow[1 - k, ty, tx] + obs, axis=1) < 2.2)
    if ok.sum() < 10:
        return np.zeros(3), rect[now, :2] - rect[prev, :2]
    x = x[ok]
    y = y[ok]
    obs = obs[ok]
    X, Y = x - t[0], y - t[1]
    Z = z[y, x]
    J = np.zeros((len(x), 2, 5))
    J[:, 0, 1] = Z
    J[:, 0, 2] = -Y
    J[:, 1, 0] = -Z
    J[:, 1, 2] = X
    J[:, 0, 3] = 1
    J[:, 1, 4] = 1
    offset = rect[now, :2] - rect[prev, :2]
    weights = np.ones(len(x))
    for _ in range(3):
        a = (J * weights[:, None, None]).reshape(-1, 5).T
        # Silhouette motion provides the independent translation constraint.
        reg = (
            np.array([0.060 * s, 0.052 * s, 0.028 * s, 0.37, 0.37]) ** 2 * weights.sum()
        )
        sol = np.linalg.solve(
            a @ J.reshape(-1, 5) + np.diag(reg),
            a @ obs.ravel() + reg * np.r_[0, 0, 0, offset],
        )
        resid = np.linalg.norm(J @ sol - obs, axis=1)
        weights = 1 / np.hypot(1, resid / (0.6 + np.median(resid)))
    return np.clip(sol[:3], -0.24, 0.24), sol[3:]


def trajectory(d, obs, v, f, c, anchor, initial):
    stats, ok, rect, masks, support = obs
    n = len(stats)
    (score, p, s, iou), R = initial
    rs = np.tile(R, (n, 1, 1))
    ts = rect[:, :2].copy()
    ts[anchor] = p
    scale = np.full(n, s)
    sub = v[:: max(1, len(v) // 800)]
    for direction in [1, -1]:
        for i in range(anchor + direction, n if direction == 1 else -1, direction):
            j = i - direction
            if not ok[i]:
                rs[i] = rs[j]
                scale[i] = scale[j]
                continue
            if ok[j]:
                dr, dt = flow_step(
                    j, i, (v, f, c), rs[j], ts[j], scale[j], masks[j], masks[i], rect, d
                )
                guess = rot(dr) @ rs[j]
                xy = 0.65 * (ts[j] + dt) + 0.35 * rect[i, :2]
            else:
                guess = rs[j]
                xy = rect[i, :2]
            prior = scale[j]

            def residual(x):
                u = (
                    (sub @ (rot(x[:3]) @ guess).T)[:, :2] * prior * np.exp(x[5])
                    + xy
                    + x[3:5] * s
                )
                return np.r_[
                    ((u @ rays).max(0) - support[i]) / s,
                    x[:3] * 0.85,
                    x[3:5] * 0.65,
                    x[5],
                    0.8 * (np.log(prior / s) + x[5]),
                ]

            sol = least_squares(
                residual, np.zeros(6), max_nfev=4, loss="soft_l1", f_scale=0.033
            ).x
            rs[i] = rot(np.clip(sol[:3], -0.055, 0.055)) @ guess
            ts[i] = xy + sol[3:5] * s
            scale[i] = np.clip(prior * np.exp(sol[5]), 0.82 * s, 1.18 * s)
    rs = ortho(smooth(rs, 1.05))
    ts = smooth(interpolate(ts, ok), 0.95)
    scale = smooth(median_filter(scale, size=5), 2.4)
    return rs, ts, scale


def fusion(d, obs, v, f, c, norm, rs, ts, sc):
    # Integrate only front-visible measurements into persistent vertex colours.
    stats, ok, rect, masks, support = obs
    candidates = np.flatnonzero(ok)
    donors = candidates[
        np.unique(
            np.linspace(0, len(candidates) - 1, min(55, len(candidates))).astype(int)
        )
    ]
    color = c.copy().astype(float)
    acc = np.zeros_like(color)
    wt = np.zeros(len(c))
    for i in donors:
        p = (v @ rs[i].T) * sc[i] + np.r_[ts[i], 0.0]
        _, _, z = raster([(p, f, c)])
        x, y = np.rint(p[:, :2]).astype(int).T
        valid = (x >= 0) & (x < 640) & (y >= 0) & (y < 480)
        x = x.clip(0, 639)
        y = y.clip(0, 479)
        clean = cv2.erode((masks[i] == 255).astype("uint8"), np.ones((3, 3), "uint8"))
        valid &= (clean[y, x] > 0) & (abs(z[y, x] - p[:, 2]) < max(0.85, 0.013 * sc[i]))
        rgb = frame_rgb(d, i)[y, x].astype(float)
        face = np.abs(norm @ rs[i, 2])
        a = valid * face**2 / np.hypot(1, np.linalg.norm(rgb - color, axis=1) / 65)
        acc += a[:, None] * rgb
        wt += a
    # Leave never-observed surfaces to the learned SAM 3D appearance.
    measured = (acc + color * 1.7) / (wt[:, None] + 1.7)
    return measured.astype("f"), float(np.mean(wt > 0))


def track(name, index, selection=0):
    d, tracks, out, n = inputs(name)
    rec = tracks[index]
    with np.load(out / "observed.npz") as db:
        obs = observations(db, index)
    stats, ok, rect, masks, support = obs
    item = (
        rec["anchors"][selection]
        if selection < len(rec["anchors"])
        else read(out / f"repair{index}.json")
    )
    a = item["frame"]
    mesh = Path(item["path"]).with_suffix(".mesh.npz")
    v, f, c, norm = material(mesh)
    fit = fit_anchor(v, f, c, frame_rgb(d, a), masks[a])
    rs, ts, sc = trajectory(d, obs, v, f, c, a, fit)
    color, fraction = fusion(d, obs, v, f, c, norm, rs, ts, sc)
    z = interpolate(stats[:, 5].copy(), ok)
    z = smooth(median_filter(z, 7), 2.0)
    save = out / f"pose{index}_{selection}.npz"
    np.savez(
        str(save) + ".tmp.npz",
        mesh=str(mesh),
        R=rs,
        t=ts,
        s=sc,
        ok=ok,
        z=z,
        color=color,
        anchor=a,
        coverage=fraction,
        score=fit[0][0],
    )
    os.replace(str(save) + ".tmp.npz", save)
    print(
        name,
        index,
        selection,
        "anchor",
        a,
        "iou",
        round(fit[0][3], 3),
        "coverage",
        round(fraction, 3),
        "degrees",
        np.round(np.degrees(np.max(np.abs(rvec(rs @ rs[a].T)), 0)), 1),
        flush=True,
    )


if __name__ == "__main__":
    track(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
