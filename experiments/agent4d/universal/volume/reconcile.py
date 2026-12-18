"""Motion-conditioned fits. All scales, bodies and time windows come from the input."""

from atlas import *
from critic import save
from scipy.spatial import ConvexHull
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d
from sequence_scene import separate
import shutil


def center(X):
    return 0.5 * (X.min(-2) + X.max(-2))


def size(X):
    return np.ptp(X, axis=-2)


def shift(a, c):
    X = a["xyz"]
    X += np.float32((c - center(X))[:, None])


def tip(a, ob):
    # Fit translation to both extrema along a stable long axis, including image borders.
    st, valid, rect, M, _ = ob
    X = a["xyz"]
    b = center(X)
    delta = []
    angles = []
    lengths = []
    for i, v in enumerate(X):
        pts = cv2.findNonZero(M[i])
        V = v[:, :2] - b[i, :2]
        if pts is None:
            delta.append([0.0, 0.0])
            angles.append(0.0)
            lengths.append(0.0)
            continue
        xy = pts[:, 0].astype(float)
        axis = lambda y: np.linalg.eigh(np.cov(y.T))[1][:, -1]
        e = axis(xy)
        e *= 1 if e[0] >= 0 else -1
        j = axis(V)
        j *= 1 if j @ e > 0 else -1
        normal = np.array([-e[1], e[0]])
        ang = np.arctan2(normal @ j, e @ j)
        angles.append(-ang)
        basis = np.stack([e, normal], 1)
        q = xy @ basis
        l, h = np.percentile(q, [0.3, 99.7], axis=0)
        lengths.append(h[0] - l[0])
        fit = 0.5 * (l + h) - center(V @ basis)
        delta.append(fit @ basis.T - b[i, :2])
    L = np.percentile(lengths, 80)
    good = valid & (np.array(lengths) > 0.7 * L)
    if good.sum() < 4:
        return
    theta = np.clip(smooth(interpolate(np.array(angles), good), 0.7), -0.24, 0.24)
    R = Rotation.from_euler("z", theta).as_matrix()
    D = interpolate(np.array(delta), good)
    D = smooth(D, 0.64)
    a["xyz"] = np.float32((X - b[:, None]) @ R.transpose(0, 2, 1) + b[:, None])
    a["R"] = R @ a["R"]
    b[:, :2] += D
    shift(a, b)


def contact(A, obs):
    k = np.argmax([np.median(np.max(x[2][:, 2:], axis=1)) for x in obs])
    tip(A[k], obs[k])
    # Estimate the closest legal separation only where the measured silhouettes meet.
    other = 1 - k
    X = A[k]["xyz"]
    Y = A[other]["xyz"]
    gap = np.linalg.norm(
        np.maximum(
            np.abs(center(X)[:, :2] - center(Y)[:, :2])
            - 0.5 * (size(X) + size(Y))[:, :2],
            0,
        ),
        axis=1,
    )
    L = np.median(size(Y).max(1))
    near = gap < L * 0.24
    if near.sum() > 2:
        delta = center(X)[:, 2] - center(Y)[:, 2]
        # Keep the target fixed and move the tool along depth, preserving its real stroke.
        sign = np.sign(np.median(delta[near])) or -1
        before = center(Y).copy()
        X[:, :, 2] += (smooth(delta, 3) * 0.2 + sign * L * 0.1 - delta)[:, None]
        separate(A, ["rigid", "rigid"])
        diff = before - center(Y)
        for a in A:
            a["xyz"] += diff[:, None]


def hinge(A, obs):
    k = int(np.argmax([np.median(x[0][:, 4]) for x in obs]))
    a = A[k]
    X = a["xyz"]
    st, valid, rect, M, _ = obs[k]
    db = dict(np.load(o / "observed.npz"))
    target = []
    areas = []
    masks = []
    for i, m in enumerate(M):
        im = frame_rgb(d, i)
        p = im[m == 255]
        if len(p):
            base = np.median(p, 0)
            dist = np.linalg.norm(im.astype("f") - base, axis=2)
            clean = (
                (m == 255) & (dist < max(49, np.percentile(dist[m == 255], 65) * 1.45))
            ).astype("uint8")
            clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, np.ones((7, 7), "uint8"))
            contours = cv2.findContours(
                clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )[0]
            if contours:
                mask = cv2.drawContours(
                    np.zeros_like(m), [max(contours, key=cv2.contourArea)], -1, 255, -1
                )
                if np.sum(mask > 0) > 0.38 * len(p):
                    m = mask
        masks.append(m)
        x, y, w, h = cv2.boundingRect(m)
        area = cv2.countNonZero(m)
        areas.append(area)
        if not area:
            target.append(np.zeros(rays.shape[1]))
            continue
        db[f"stats{k}"][i, :5] = x, y, w, h, area
        db[f"m{k}_{i}"] = cv2.imencode(".png", m[y : y + h, x : x + w])[1]
        target.append((cv2.convexHull(cv2.findNonZero(m))[:, 0] @ rays).max(0))
    np.savez(o / "observed.npz", **db)
    # Fit the same mesh in both temporal directions from the most visible frame.
    t = int(np.argmax(areas))
    V = X[t] - center(X[t])
    pts = V[ConvexHull(V).vertices]
    target = np.array(target)
    scale = np.sqrt(areas[t])
    # When broad panel leaves coincide in projection, close the normal gap
    # continuously, retaining the unfolded reference at maximum support.
    normal = np.linalg.eigh(np.cov(V.T))[1][:, 0]
    frac = smooth(np.asarray(areas, float) / areas[t], 1.1)
    close = np.clip((0.92 - frac) / 0.29, 0, 1)
    close *= np.clip((np.ptp(V @ normal) / np.ptp(V, axis=0).max() - 0.10) / 0.10, 0, 1)

    def local(v, i):
        return v - 0.87 * close[i] * np.outer(v @ normal, normal)

    save(o / "hinge_state.json", dict(closure=close.tolist()))

    def fit(i, p):
        def residual(z):
            h = ((local(pts, i) @ rot(z[:3])[:2].T + z[3:]) @ rays).max(0)
            return np.r_[
                h - target[i], (z[:3] - p[:3]) * scale * 0.09, (z[3:] - p[3:]) * 0.18
            ]

        return least_squares(residual, p, loss="soft_l1", f_scale=4, max_nfev=17).x

    pose = np.zeros((n, 5))
    pose[t] = fit(t, np.r_[0.0, 0.0, 0.0, center(X[t])[:2]])
    for seq, step in [(range(t - 1, -1, -1), -1), (range(t + 1, n), 1)]:
        for i in seq:
            p = pose[i - step]
            pose[i] = fit(i, p) if areas[i] > 0.12 * areas[t] else p
    P = smooth(pose, 0.84)
    R = rot(P[:, :3])
    a["xyz"] = np.float32(
        np.stack([local(V, i) for i in range(n)]) @ R.transpose(0, 2, 1)
        + np.c_[P[:, 3:], np.zeros(n)][:, None]
    )
    a["R"] = R @ a["R"][t]
    # An occluded object must stay on the far side when the panel rises.
    q = 1 - k
    B = A[q]
    Z = center(B["xyz"])
    seen = obs[q][1]
    zz = []
    for i, (v, u) in enumerate(zip(a["xyz"], B["xyz"])):
        z = raster([(v, a["tri"], a["color"])])[2]
        x, y = np.rint(u[:, :2]).astype(int).T
        g = z[np.clip(y, 0, 479), np.clip(x, 0, 639)]
        ok = g < 1e5
        zz.append(np.median(g[ok]) if ok.sum() > 5 else np.nan)
    ref = np.asarray(zz)
    ok = np.isfinite(ref)
    if ok.any():
        ref = smooth(interpolate(ref, ok), 3)
        sign = smooth(np.where(seen, -1.0, 1.0), 1.45)
        Z[:, 2] = ref + sign * (size(B["xyz"])[:, 2] * 0.6 + np.ptp(V @ normal) * 0.44)
        shift(B, Z)
    separate(A, ["rigid", "rigid"])


def cover(A, obs):
    # Arrest depth drift of inactive bodies. Use full observations after uncovering
    # to reconstruct the support point hidden at the beginning.
    s = [np.median(x[0][:, 4]) for x in obs]
    k = int(np.argmin(s))
    others = [j for j in range(len(A)) if j != k]
    moving = max(others, key=lambda j: np.ptp(obs[j][2][:, :2], 0).sum())
    B = A[k]
    H = A[moving]
    st, ok, r, M, S = obs[k]
    good = ok & (st[:, 4] > 0.7 * np.percentile(st[:, 4], 95))
    xy = np.median(r[good, :2], 0)
    base = np.median((r[good, 1] + 0.5 * r[good, 3]))
    h = center(H["xyz"])
    v = center(B["xyz"])
    z = np.median(h[:, 2])
    floor = np.percentile(H["xyz"][:, :, 1].max(1), 91)
    # Estimate a common support in the image, without clamping raised bodies.
    for j in others:
        a = A[j]
        C = center(a["xyz"])
        C[:, 2] = z
        if (
            j != moving
            and np.ptp(obs[j][2][:, :2], 0).max() < np.median(obs[j][2][:, 2:]) * 0.06
        ):
            a["xyz"][:] = a["xyz"][len(C) // 2]
            C[:] = np.median(C, 0)
        shift(a, C)
    b = size(B["xyz"]).mean(0)
    p = np.r_[xy, z]
    p[1] = min(base, floor) - 0.5 * b[1]
    if np.linalg.norm(np.ptp(r[good, :2], 0)) < 0.75 * b[0]:
        v[:] = p
    else:
        v[:, :2] = smooth(interpolate(r[:, :2].copy(), good), 0.85)
        v[:, 2] = z
    shift(B, v)
    # Find the smallest lateral/depth correction making the hidden instance fit
    # the open volume during the initial overlap, retaining the full mesh.
    anchor = int(np.argmin(np.where(ok, st[:, 4], 1e20)))
    from scipy.spatial import cKDTree

    shell = cKDTree(H["xyz"][anchor])
    V = B["xyz"][anchor]
    offsets = np.linspace(-0.39, 0.39, 11) * b[0]
    best = None
    for dx in offsets:
        for dz in offsets:
            delta = np.array([dx, 0, dz])
            dist = shell.query((V[::6] + delta))[0]
            cost = (
                max(0, 0.055 * b[0] - np.percentile(dist, 2)) ** 2
                + 0.012 * dx * dx
                + 0.003 * dz * dz
            )
            if best is None or cost < best[0]:
                best = cost, delta
    B["xyz"] += best[1].astype("f")


def piston(A, obs):
    # Estimate the moving boundary along the tube from cross-sectional color,
    # rejecting single pixels, bright glare and the hand outside the silhouette.
    a = A[0]
    X = a["xyz"]
    st, valid, r, M, S = obs[0]
    profiles = []
    axes = []
    g = np.linspace(0.01, 0.99, 112)
    for i, v in enumerate(X):
        e = np.linalg.eigh(np.cov(v[:, :2].T))[1][:, -1]
        if i == 0:
            # End that moves the least is the fixed outlet.
            direction = np.sign(e[0]) or 1
            ref = e * direction
        if e @ ref < 0:
            e = -e
        p = v[:, :2] @ e
        u = (p - p.min()) / np.ptp(p)
        axes.append(u)
        xy = cv2.findNonZero(M[i])[:, 0]
        im = frame_rgb(d, i)
        q = (xy @ e - p.min()) / np.ptp(p)
        sample = im[xy[:, 1], xy[:, 0]]
        profiles.append(
            [
                np.median(sample[abs(q - x) < 0.018], axis=0)
                if (abs(q - x) < 0.018).any()
                else [np.nan] * 3
                for x in g
            ]
        )
    arr = np.array(profiles)
    fill = np.nanmedian(arr, axis=0)
    arr = np.where(np.isfinite(arr), arr, np.nan_to_num(fill, nan=190))
    arr = median_filter(arr, size=(5, 3, 1))
    contrast = np.ptp(arr, 2)
    rim = np.argmax(np.median(contrast, axis=0) * ((g > 0.43) & (g < 0.84)))
    end = g[rim] if rim else 0.64
    db = dict(np.load(o / "illumination.npz"))
    old = db["color0"]
    new = old.copy()
    for i, u in enumerate(axes):
        body = (u > 0.07) & (u < end - 0.06)
        j = np.minimum(len(g) - 1, np.int32(u[body] * len(g)))
        measured = arr[i, j]
        low = np.clip((180 - measured.mean(1)) / 110, 0, 1)
        new[i, body] = (
            measured * 0.68
            + np.array([238, 231, 226])[None] * (1 - low[:, None] * 0.66) * 0.32
        )
        # Keep the grip clean and retain the observed colored collar.
        new[i, u > end + 0.08] = np.maximum(new[i, u > end + 0.08], 192)
    db["color0"] = smooth(new, 0.82).astype("f")
    np.savez(o / "illumination.npz", **db)
    tip(a, obs[0])


def free(A, obs):
    for k, a in enumerate(A):
        tip(a, obs[k])


def carrier(A, obs):
    # Estimate relative pose from the parent vertices, not a shared screen shift.
    k = int(np.argmax([np.median(z[0][:, 4]) for z in obs]))
    j = 1 - k
    B = A[k]
    H = A[j]
    X = B["xyz"]
    V = H["xyz"]
    P = X.mean(1)
    st, seen, r, M, S = obs[j]
    good = seen & (st[:, 4] > 0.48 * np.percentile(st[seen, 4], 85))
    ids = np.flatnonzero(good)
    anchor = ids[st[ids, 4].argmax()]
    W = X[anchor] - P[anchor]
    Q = ortho((X[:, ::9] - P[:, None]).transpose(0, 2, 1) @ W[::9])
    U = V[anchor] - center(V[anchor])
    C = center(V[anchor]) - P[anchor]
    idx = ids[np.linspace(0, len(ids) - 1, min(len(ids), 10), dtype=int)]
    from scipy.spatial import cKDTree

    shell = cKDTree(W)
    e = np.linalg.eigh(np.cov(W.T))[1]
    lo, hi = np.percentile(W @ e, [0.5, 99.5], axis=0)
    surface = [raster([(X[i], B["tri"], B["color"])])[2] for i in idx]

    def assess(V0):
        z = shell.query(V0[::5])[0]
        inside = np.mean(np.all(((V0 @ e) > lo) & ((V0 @ e) < hi), axis=1))
        vis = []
        for z0, i in zip(surface, idx):
            v = V0 @ Q[i].T + P[i]
            depth = raster([(v, H["tri"], H["color"])])[2]
            mask = depth < z0
            goal = M[i] > 0
            vis.append((mask & goal).sum() / max(1, (mask | goal).sum()))
        return float(
            np.mean(vis)
            + 0.24 * inside
            - 0.32 * np.mean(z < 0.018 * np.ptp(U, axis=0).max())
        )

    L = np.ptp(U, axis=0).max()
    options = []
    for dz in np.linspace(-0.15, 0.56, 9):
        for s in (1.0, 0.94):
            V0 = U * s + C + [0, 0, dz * L]
            options.append((assess(V0) - 0.05 * abs(dz) - 0.08 * abs(1 - s), dz, s))
    best, dz, s = max(options)
    Y = (U * s + C + [0, 0, dz * L]) @ Q.transpose(0, 2, 1) + P[:, None]
    # Add relative motion only if robust long-axis evidence exists.
    aspect = np.ptp(U @ np.linalg.eigh(np.cov(U.T))[1], 0)
    if aspect[-1] > 2.5 * aspect[-2] and good.sum() > 0.1 * n:
        angle = np.zeros(n)
        delta = np.zeros((n, 2))
        for i in ids:
            q = cv2.findNonZero(M[i])[:, 0]
            direction = lambda v: np.linalg.eigh(np.cov(v.T))[1][:, -1]
            a = direction(q)
            b = direction(Y[i, :, :2])
            a *= np.sign(a @ b)
            angle[i] = np.arctan2(a[1] * b[0] - a[0] * b[1], a @ b)
            delta[i] = r[i, :2] - center(Y[i])[:2]
        wt = smooth(good.astype(float), 2.0)
        ang = wt * smooth(np.clip(interpolate(angle, good), -0.69, 0.69), 1.05)
        T = (
            smooth(np.clip(interpolate(delta, good), -L * 0.22, L * 0.22), 1.15)
            * wt[:, None]
        )
        R = Rotation.from_euler("z", ang).as_matrix()
        y = center(Y)[:, None]
        Y = (Y - y) @ R.transpose(0, 2, 1) + y
        Y[:, :, :2] += T[:, None]
        Q = R @ Q
    H["xyz"] = Y.astype("f")
    H["R"] = Q @ H["R"][anchor]
    save(o / "relative_fit.json", dict(anchor=int(anchor), score=best, dz=dz, scale=s))
    # Reject foreground material baked onto the host's inner surface.
    db = dict(np.load(o / "atlas.npz"))
    layer = db[f"layer{k}"]
    color = db[f"color{k}"]
    f = B["tri"]
    pixels = np.vstack([frame_rgb(d, i)[M[i] == 255][::4] for i in idx]).astype(float)
    hue = (
        np.median(pixels[np.ptp(pixels, axis=1) > 45], 0)
        if np.mean(np.ptp(pixels, axis=1) > 45) > 0.2
        else None
    )
    if hue is not None:

        def similar(c):
            return (np.linalg.norm(unit(np.float32(c)) - unit(hue), axis=-1) < 0.14) & (
                np.ptp(c.astype(float), axis=-1) > 47
            )

        bad = similar(color)
        if 0 < bad.sum() < 0.15 * len(bad):
            q = cKDTree(W[~bad])
            _, nn = q.query(W[bad], k=8)
            color[bad] = np.median(color[~bad][nn], 1)
        uv = layer[:, 1:].reshape(-1, 3, 3)
        x, y = np.rint(uv[:, :, :2].mean(1)).astype(int).T
        donor = db["frames"][layer[:, 0].astype(int), y.clip(0, 479), x.clip(0, 639)]
        block = similar(donor) | bad[f].any(1)
        if block.mean() < 0.22:
            uv[block, :, 2] = 0.0
        np.savez(o / "atlas.npz", **db)


def transfer(A, obs):
    from PIL import Image
    from critic import query

    events = read(o / "atlas.json")["events"]
    assert len(events) == len(A) - 1
    X = A[0]["xyz"][0]
    c = center(X)
    w, h, _ = size(X)
    up = np.linalg.eigh(np.cov(X.T))[1][:, 0]
    up *= np.sign(up[1])
    side = unit(np.cross(up, [0.0, 0.0, 1.0]))
    back = np.cross(side, up)

    # Learn foreground chroma from the original top surface, excluding the borders.
    def patch(i):
        im = frame_rgb(d, i)
        x, y = c[:2].astype(int)
        return im[max(0, y - int(h)) : y + 2, x - int(0.26 * w) : x + int(0.26 * w)]

    color = np.median(patch(0).reshape(-1, 3), 0)
    direction = np.sign(np.median([center(a["xyz"][-1])[0] - c[0] for a in A[1:]]))

    def region(i):
        im = frame_rgb(d, i).astype("f")
        F = im / np.maximum(1, im.sum(2, keepdims=True))
        m = (np.linalg.norm(F - color / color.sum(), axis=2) < 0.126) & (
            im.mean(2) > 43
        )
        m[: max(0, int(c[1] - w * 1.38))] = False
        m[int(c[1] + h) :] = False
        m[:, (np.arange(640) - c[0]) * direction < 0.55 * w] = False
        m = cv2.morphologyEx(
            m.astype("uint8"), cv2.MORPH_CLOSE, np.ones((9, 9), "uint8")
        )
        return m

    pool = []
    for u in range(max(0, n - 20), n, 2):
        y, x = np.where(region(u))
        if len(x) > 0.06 * w * h:
            pool.append([np.median(x), np.percentile(y, 91)])
    if pool:
        target = np.median(pool, axis=0)
    else:
        target = np.median([center(a["xyz"][-1])[:2] for a in A[1:]], 0)
    rows = []
    for l, r in events:
        rows.append(
            np.hstack(
                [
                    cv2.resize(frame_rgb(d, i), (177, 133))
                    for i in np.linspace(l, min(n - 1, r + 4), 4, dtype=int)
                ]
            )
        )
    prompt = (
        read(o / "input.json")["scene"]
        + ' Each row shows consecutive views of a transfer. Choose tool flip only when a raised layer turns over revealing a different face, otherwise slide. One choice per row, in order. Return {"tool":["slide","flip",...]} for '
        + str(len(rows))
        + " rows."
    )
    labels = query(
        Path("."),
        "route_only",
        prompt,
        [Image.fromarray(np.vstack(rows)[:, :, ::-1])],
        lambda a: (
            len(a.get("tool", [])) == len(rows)
            and all(s in ["slide", "flip"] for s in a["tool"])
        ),
    )["tool"]
    spread = np.ptp(X @ side)
    travel = max(abs(target[0] - c[0]), spread * 1.12) / abs(side[0])
    top = float((X @ up).min())
    floor = float((X @ up).max())
    dest = min(floor, top + np.ptp(X @ up))
    record = []
    stack = top
    starts = {}
    for j in reversed(range(1, len(A))):
        a = A[j]
        th = np.ptp(a["xyz"][0] @ up)
        starts[j] = stack - 0.5 * th - 0.55
        stack -= th + 0.55
    for j, ((l, r), action) in enumerate(zip(events, labels), 1):
        a = A[j]
        v = a["xyz"][0]
        v = v - center(v)
        v -= up * (0.5 * ((v @ up).max() + (v @ up).min()))
        u = np.clip((np.arange(n) - l) / max(1, r - l), 0, 1)
        tau = u * u * (3 - 2 * u)
        flip = action == "flip"
        R = rot(np.outer(tau * np.pi if flip else np.sin(np.pi * tau) * 0.12, back))
        Y = v @ R.transpose(0, 2, 1)
        start = c + up * (starts[j] - c @ up)
        end = (
            c
            + direction * travel * side
            + up * (dest - 0.5 * np.ptp(Y[-1] @ up) - 0.55 - c @ up)
        )
        dest = end @ up - 0.5 * np.ptp(Y[-1] @ up)
        # Lift before traversing, lower after clearance. Fit lift to elevated foreground.
        peaks = []
        for i in range(l, r + 1, 2):
            y, x = np.where(region(i))
            if len(y) > w * h * 0.07:
                peaks.append(c[1] - np.percentile(y, 4))
        lift = np.clip(np.max(peaks, initial=h) - h * 0.46, w * 0.17, w * 0.85)
        f = np.clip((u - 0.16) / 0.68, 0, 1)
        f = f * f * (3 - 2 * f)
        path = start + f[:, None] * (end - start)
        margin = np.minimum(1, np.minimum(u, 1 - u) * 6)
        extra = np.maximum(0, (Y @ up).max(1) - 0.5 * np.ptp(v @ up))
        path -= np.outer(margin * (lift + np.ptp(X @ up) * 2) + extra, up)
        a["xyz"] = np.float32(Y + path[:, None])
        a["R"] = R @ a["R"][0]
        record.append(dict(start=int(l), stop=int(r), tool=action, lift=float(lift)))
    save(o / "transfer.json", dict(destination=target.tolist(), events=record))


def constrain(A, obs):
    # Inset a carried part in its last verified parent coordinate system before
    # applying residual motion. No template or scale search on hidden frames.
    if tool == "carrier":
        k = int(np.argmax([np.median(z[0][:, 4]) for z in obs]))
        j = 1 - k
        H = A[j]
        prior = dict(np.load(Path("baseline") / f"object{j}.npz"))
        X = prior["xyz"]
        b = center(X)
        y = center(H["xyz"])
        # Preserve original shape. Interpolate orientation on SO(3).
        L = H["xyz"][:, ::7] - y[:, None]
        T = X[:, ::7] - b[:, None]
        R = ortho(L.transpose(0, 2, 1) @ T)
        weight = float(os.environ.get("GAIN", ".35"))
        R = rot(rvec(R) * weight)
        H["xyz"] = np.float32(
            (X - b[:, None]) @ R.transpose(0, 2, 1) + (b + weight * (y - b))[:, None]
        )
        H["R"] = R @ prior["R"]
    elif tool == "cover":
        k = int(np.argmin([np.median(z[0][:, 4]) for z in obs]))
        j = max(
            [j for j in range(len(A)) if j != k],
            key=lambda j: np.ptp(obs[j][2][:, :2], 0).sum(),
        )
        m = A[j]
        b = A[k]
        X = m["xyz"]
        V = b["xyz"]
        C = center(X)
        P = center(V)
        E = size(X)
        H = size(V)
        side = np.sign(C[-1, 0] - P[-1, 0]) or 1
        # The resting object can be partially hidden under a tilted rim. Measure
        # its unoccluded image position from the strongest observations.
        st, ok, r, *_ = obs[k]
        good = ok & (st[:, 4] > 0.78 * np.percentile(st[:, 4], 95))
        P[:, :2] = np.median(r[good, :2], 0)
        P[:, 2] = np.median(C[:, 2])
        shift(b, P)
        bottom = X[:, :, 1].max(1)
        top = V[:, :, 1].min(1)
        gap = bottom - top
        dx = np.abs(C[:, 0] - P[:, 0])
        inner = np.maximum(1, (E[:, 0] - H[:, 0]) * 0.5 - 4.0)
        outer = (E[:, 0] + H[:, 0]) * 0.5 + 3
        sweep = (dx > inner) & (dx < outer)
        if sweep.any():
            # Keep a measured lift, create clearance at both endpoints of every
            # swept interval and move the cover aside before lowering it again.
            above = gap < 0.3 * H[:, 1]
            first = int(gap.argmin())
            end = first
            while end + 1 < n and above[end + 1]:
                end += 1
            before = np.arange(n) < first
            C[before, 0] = np.clip(
                C[before, 0],
                P[before, 0] - 0.5 * inner[before],
                P[before, 0] + 0.5 * inner[before],
            )
            after = np.arange(n) > end
            C[after, 0] = P[after, 0] + side * np.maximum(dx[after], outer[after])
            C[:, 0] = smooth(C[:, 0], 1.25)
            dx = np.abs(C[:, 0] - P[:, 0])
            sweep = (dx > 0.68 * inner) & (dx < outer - 0.1)
            from scipy.ndimage import maximum_filter1d

            lift = maximum_filter1d(np.where(sweep, np.maximum(gap + 3, 0), 0), 3)
            C[:, 1] -= np.maximum(lift, smooth(lift, 1.5))
            shift(m, C)
    elif tool == "piston":
        db = dict(np.load(o / "illumination.npz"))
        a = db["color0"]
        chrom = np.ptp(np.median(a, 0), axis=1)
        a[:, chrom > 68] = np.median(a[:, chrom > 68], 0)
        db["color0"] = a
        np.savez(o / "illumination.npz", **db)
    elif tool == "contact":
        j = int(np.argmax([np.median(q[2][:, 2:].max(1)) for q in obs]))
        prior = dict(np.load(Path("baseline") / f"object{j}.npz"))
        target = np.ptp(obs[j][2][:, :2], 0)
        err = lambda x: np.linalg.norm(np.ptp(center(x["xyz"])[:, :2], 0) - target)
        if err(A[j]) >= err(prior):
            A[:] = data(Path("baseline"))
        p = o / "illumination.npz"
        if p.exists():
            light = dict(np.load(p))
            key = f"color{j}"
            if key in light:
                z = light[key].astype("f")
                # Remove green-screen leakage only where the surface is neutral
                # over time. Retain the measured temporal intensity variation.
                mid = np.percentile(z, 75, axis=0)
                neutral = np.ptp(mid, axis=1) < 45
                g = z[:, :, 1] - np.maximum(z[:, :, 0], z[:, :, 2])
                use = (g > 6) & neutral[None]
                z[:, :, 1][use] -= g[use] * 0.83
                light[key] = np.uint8(np.clip(z, 0, 255))
                np.savez(p, **light)


def fit_aperture(A, obs):
    k = int(np.argmin([np.median(z[0][:, 4]) for z in obs]))
    j = max(
        [i for i in range(len(A)) if i != k],
        key=lambda i: np.ptp(obs[i][2][:, :2], 0).sum(),
    )
    H = A[j]
    B = A[k]
    X = H["xyz"]
    Y = B["xyz"]
    p = center(Y)
    c = center(X)
    rings = []
    sizes = []
    for v in X:
        axis = np.linalg.eigh(np.cov(v.T))[1][:, -1]
        axis *= np.sign(axis[1])
        u = v @ axis
        band = v[u > u.max() - 0.08 * np.ptp(u)]
        # Fit the aperture on the end plane, not the center of the bounding box.
        projected = band + np.outer(u.max() - band @ axis, axis)
        center0 = center(projected)
        rad = np.linalg.norm(projected - center0, axis=1)
        if np.percentile(rad, 5) < 0.56 * np.median(rad):
            return
        rings.append(center0)
        sizes.append(np.percentile(rad, 2))
    rings = np.array(rings)
    r = np.percentile(sizes, 15)
    radius = np.percentile(np.linalg.norm(Y - p[:, None], axis=2), 99.99)
    shrink = min(1.0, (r - 2.0) / radius)
    if shrink < 0.8:
        return
    B["xyz"] = np.float32(p[:, None] + (Y - p[:, None]) * shrink)
    gap = X[:, :, 1].max(1) - B["xyz"][:, :, 1].min(1)
    pivot = np.argmin(gap)
    if pivot <= 0:
        return
    # Keep the carried rim centered throughout extraction. Start the free
    # lateral stroke only when the load is below the leading edge.
    clear = np.flatnonzero((np.arange(n) <= pivot) & (gap > -3.0))
    last = min(pivot, int(clear[-1] + 1)) if len(clear) else 0
    f = np.clip((np.arange(n) - last) / max(1, pivot - last), 0, 1)
    f = f * f * (3.0 - 2 * f)
    c[:, [0, 2]] += (p - rings)[:, [0, 2]] * (1.0 - f[:, None])
    shift(H, c)
    save(
        o / "aperture.json",
        dict(
            inner_radius=float(r),
            radius=float(radius),
            scale=float(shrink),
            release=int(last),
        ),
    )


def audit(A, obs):
    rep = {}
    for k, (a, ob) in enumerate(zip(A, obs)):
        st, valid, r, M, _ = ob
        ids = np.flatnonzero(valid)
        ix = np.unique(ids[np.linspace(0, len(ids) - 1, min(45, len(ids)), dtype=int)])
        prior = dict(np.load(Path("baseline") / f"object{k}.npz"))

        def evalmesh(mesh):
            x = mesh["xyz"]
            v = center(x)[:, :2]
            val = []
            for i in ix:
                m = raster([(x[i], mesh["tri"], mesh["color"])])[1] > 0
                ref = M[i] == 255
                val.append((m & ref).sum() / max((m | ref).sum(), 1))
            return dict(
                mean_iou=float(np.mean(val)),
                start_iou=float(np.mean(val[:4])),
                travel=np.ptp(v[ids], 0).tolist(),
            )

        rep[str(k)] = dict(
            previous=evalmesh(prior),
            current=evalmesh(a),
            measured=np.ptp(r[ids, :2], 0).tolist(),
        )
    save(o / "before_after.json", rep)
    print(rep, flush=True)


def finish(A):
    for k, a in enumerate(A):
        assert np.isfinite(a["xyz"]).all() and len(a["xyz"]) == n
        a["center"] = center(a["xyz"])
        np.savez(o / f"object{k}.npz", **a)
    info = read(o / "atlas.json")
    info.update(hash=digest(o), refit=tool)
    save(o / "atlas.json", info)
    if (o / "illumination.npz").exists():
        light = dict(np.load(o / "illumination.npz"))
        light.update(hash=digest(o))
        np.savez(o / "illumination.npz", **light)


name = next(iter(read("jobs.json")))
d, t, o, n = inputs(name)
tool = read(o / "audit_route.json")["tool"]
A = data(Path("baseline"))
obs = [observations(np.load(o / "observed.npz"), k) for k in range(len(t))]
handlers = {
    fn.__name__: fn for fn in (cover, contact, hinge, piston, transfer, carrier, free)
}
handlers[tool](A, obs)
constrain(A, obs)
if tool == "cover":
    fit_aperture(A, obs)
finish(A)
obs = [observations(np.load(o / "observed.npz"), k) for k in range(len(t))]
audit(A, obs)
