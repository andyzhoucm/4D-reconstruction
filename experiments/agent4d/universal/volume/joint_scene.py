"""Joint multi-body Sim(3) fitting. Optimize a shared shape scale per body,
recover contacts from image support, and retain world-space rest constraints."""

from table_scene import *
from scipy.ndimage import maximum_filter1d
from scipy.optimize import least_squares


def intervals(ok):
    return np.flatnonzero(np.diff(np.r_[False, ok, False])).reshape(-1, 2)


def hold(x, w):
    # Estimate rest intervals at the measurement resolution. Do not low-pass
    # actual lifts or set an unobserved displacement to zero.
    r = median_filter(x, size=(5, 1))
    span = maximum_filter1d(r, 7, axis=0) + maximum_filter1d(-r, 7, axis=0)
    still = np.linalg.norm(span, axis=1) < max(2.8, 0.10 * w)
    r = x.copy()
    for i, j in intervals(still):
        if j - i >= 4:
            r[i:j] = np.median(x[i:j], 0)
    return smooth(r, 0.77), still


def prepare(obs):
    st, ok, rect, M, S = obs
    wh = np.median(st[ok, 2:4], axis=0)
    clean = ok & np.all(abs(st[:, 2:4] / wh - 1) < 0.28, axis=1)
    xy = rect[:, :2].copy()
    # Robustly eliminate isolated implausible detection jumps.
    for _ in range(2):
        xy = interpolate(xy, clean)
        clean &= np.linalg.norm(
            median_filter(xy, size=(5, 1)) - xy, axis=1
        ) < 0.55 * max(wh)
    xy, rest = hold(interpolate(xy, clean), max(wh))
    return xy, wh, clean, rest


def stack_test(obs):
    Q = [prepare(x) for x in obs]
    hits = 0
    for k, (x, w, seen, r) in enumerate(Q):
        for j, (b, h, ok, s) in enumerate(Q):
            if k == j:
                continue
            contact = (abs(x[:, 0] - b[:, 0]) < 0.62 * h[0]) & (
                abs(x[:, 1] - b[:, 1] + 0.5 * (h[1] + w[1])) < 0.20 * w[1]
            )
            hits = max(hits, int((contact & seen & ok & r & s).sum()))
    return hits >= max(4, 0.04 * len(obs[0][0]))


def fit_axes(v, f):
    R = orient(v, f)
    N = unit_normals(v @ R.T, f)
    area = np.linalg.norm(
        np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1
    )
    lateral = abs(N[:, 1]) < 0.18
    angle = np.arctan2(N[:, 2], N[:, 0])
    harm = np.sum(area[lateral] * np.exp(4j * angle[lateral])) / max(
        0.0001, area[lateral].sum()
    )
    if abs(harm) > 0.42:
        R = rot(np.array([0.0, np.angle(harm) / 4.0, 0.0])) @ R
    return R


def prototype(rec, obs, Q, d, C):
    st, ok, rect, M, S = obs
    xy, wh, seen, rest = Q
    ii = np.flatnonzero(seen)
    ii = ii[np.linspace(0, len(ii) - 1, min(len(ii), 12), dtype=int)]
    samples = [frame_rgb(d, i)[M[i] == 255] for i in ii]
    rgb = np.median(np.vstack(samples), axis=0)
    best = None
    for a in rec["anchors"]:
        p = Path(a["path"]).with_suffix(".mesh.npz")
        if not p.exists():
            continue
        v, f, c, _ = material(p)
        R = fit_axes(v, f)
        u = v @ R.T
        u -= extent(u)[0]
        target = np.ptp(u @ C.T, axis=0)[:2]
        scale = wh @ target / (target @ target)
        err = (
            np.linalg.norm(target * scale / wh - 1)
            + np.linalg.norm(np.median(c, 0) - rgb) / 125
        )
        # Prefer established broad support over a tapered or tilted base.
        edge = u[:, 1].max() - u[:, 1]
        err += 0.10 * np.percentile(edge, 8)
        if best is None or err < best[0]:
            best = (err, v, f, c, R, scale, a, p)
    return best


def solve(name):
    d, t, o, n = inputs(name)
    db = np.load(o / "observed.npz")
    obs = [observations(db, k) for k in range(len(t))]
    Q = [prepare(q) for q in obs]
    K = len(t)
    xy = np.stack([x[0] for x in Q])
    wh = np.stack([x[1] for x in Q])
    good = np.stack([x[2] for x in Q])
    rest = np.stack([x[3] for x in Q])
    foot = xy[:, :, 1] + wh[:, 1, None] * 0.5
    ceiling = xy[:, :, 1] - wh[:, 1, None] * 0.5
    origin = float(np.percentile(foot[good], 96))
    # A near-orthographic camera sees a small depth-dependent change of base height.
    stable = good & rest & (foot > origin - 0.33 * np.median(wh[:, 1]))
    dep = np.stack([q[0][:, 5] for q in obs]) * 640.0
    tilt = (
        np.clip(-np.polyfit(dep[stable], foot[stable], 1)[0], 0.035, 0.19)
        if np.ptp(dep[stable]) > 10
        else 0.06
    )
    C = rot(np.array([np.arctan(tilt), 0.0, 0.0]))
    pr = [prototype(t[k], obs[k], Q[k], d, C) for k in range(K)]
    parent = np.full((K, n), -1, int)
    hidden = np.zeros((K, n), bool)
    for k in range(K):
        for j in range(K):
            if j == k:
                continue
            ok = (abs(foot[k] - ceiling[j]) < 0.26 * wh[k, 1]) & (
                abs(xy[k, :, 0] - xy[j, :, 0]) < 0.65 * wh[j, 0]
            )
            parent[k, ok] = j
        for start, end in intervals(~good[k]):
            if end - start < max(6, 0.06 * n) or start == 0 or end == n:
                continue
            # A body disappearing into an occluder cannot simply freeze in front.
            nearby = [
                j
                for j in range(K)
                if j != k
                and wh[j, 0] > wh[k, 0] * 1.18
                and abs(xy[j, start, 0] - xy[k, start, 0]) < wh[j, 0]
            ]
            if not nearby:
                continue
            j = max(nearby, key=lambda j: wh[j, 1])
            hidden[k, start:end] = True
            a = np.arange(end - start)
            mix = np.clip(
                np.minimum(a + 1, end - start - a) / min(7, 0.25 * (end - start)), 0, 1
            )
            xy[k, start:end] = (1 - mix[:, None]) * xy[k, start:end] + mix[
                :, None
            ] * xy[j, start:end]
            parent[k, start:end] = -1
    # Joint 7-DoF least squares across the contact graph. Rigid scale and
    # orientation are shared through rest spans instead of chasing noisy masks.
    sub = []
    reference = []
    for k, (_, v, f, c, R, s, a, p) in enumerate(pr):
        sub.append(v[:: max(1, len(v) // 480)] @ R.T * s)
        S = obs[k][-1]
        ix = good[k] & rest[k]
        if not ix.any():
            ix = good[k]
        reference.append(np.median(S[ix] - xy[k, ix] @ rays, axis=0))
    edge = []
    for i, j in itertools.permutations(range(K), 2):
        ix = (parent[i] == j) & good[i] & good[j] & rest[i]
        if ix.sum() > 3:
            edge.append((i, j, np.median(xy[j, ix, 1] - xy[i, ix, 1])))

    def residual(p):
        x = p.reshape(K, 7)
        terms = []
        heights = []
        for k, (q, v) in enumerate(zip(x, sub)):
            u = (v @ rot(q[3:6]).T) * np.exp(q[6])
            u -= extent(u)[0]
            dims = np.ptp(u, axis=0)
            heights.append(0.5 * dims[1])
            pred = ((u + q[:3]) @ C.T)[:, :2] @ rays
            terms.extend(
                [
                    (pred.max(0) - reference[k]) / 2,
                    q[:3] / [2, 2, 7],
                    q[3:6] * 44,
                    [q[6] * 7],
                ]
            )
        for i, j, h in edge:
            terms.append(
                [
                    (heights[i] + heights[j] - h + x[i, 1] - x[j, 1]) * 2,
                    (x[i, 2] - x[j, 2]) * 0.3,
                ]
            )
        return np.concatenate(terms)

    sol = least_squares(residual, np.zeros(K * 7), loss="soft_l1", max_nfev=20)
    q = sol.x.reshape(K, 7)
    local = []
    rotations = []
    for k, (_, v, f, c, R, s, a, p) in enumerate(pr):
        r = rot(q[k, 3:6]) @ R
        rotations.append(r)
        u = v @ r.T * s * np.exp(q[k, 6])
        u -= extent(u)[0]
        local.append(u)
    half = np.array([np.ptp(u, 0) * 0.5 for u in local])
    P = np.zeros((K, n, 3))
    static = np.zeros((K, n), bool)
    for k in range(K):
        x = xy[k] + (q[k, :3] @ C.T)[:2]
        P[k, :, 0] = x[:, 0]
        Z = (origin - x[:, 1] - half[k, 1] * C[1, 1]) / C[2, 1]
        Z = np.clip(Z, -wh[k, 1] * 0.55, wh[k, 1] * 1.55)
        Z[hidden[k]] = half[:, 2].max() + half[k, 2] + 4.0
        P[k, :, 2] = smooth(Z, 1.35)
        P[k, :, 1] = np.minimum(
            -half[k, 1], (x[:, 1] - origin + C[2, 1] * P[k, :, 2]) / C[1, 1]
        )
        static[k] = rest[k] & (parent[k] < 0)
        P[k, static[k], 1] = -half[k, 1]
    # Stable supports are projected exactly at each frame. Contacts are
    # solved in depth and in-plane, never by lifting a resting object.
    for _ in range(K):
        for k, j in itertools.permutations(range(K), 2):
            ok = parent[k] == j
            P[k, ok, 1] = P[j, ok, 1] - half[j, 1] - half[k, 1] - 0.18
            P[k, ok, 2] = P[j, ok, 2]
    for k in range(K):
        for start, end in intervals((parent[k] < 0) & ~rest[k]):
            if end - start > 2:
                P[k, start:end, 2] = np.linspace(
                    P[k, max(0, start - 1), 2], P[k, min(n - 1, end), 2], end - start
                )
    # Lock resting bodies; solve swept separation using one depth ordering
    # per overlapping interval. A changing sign would tunnel across the support.
    from scipy.ndimage import binary_dilation, binary_closing

    for k in range(K):
        reliable = rest[k].copy()
        for a, b in intervals(reliable):
            if b - a >= 5:
                P[k, a:b] = np.median(P[k, a:b], axis=0)
        moving = ~reliable
        cur = smooth(P[k], 1.10)
        P[k, moving] = cur[moving]
        P[k, :, 1] = np.minimum(P[k, :, 1], -half[k, 1])
        for j in range(K):
            ix = parent[k] == j
            if ix.any():
                P[k, ix, 1] = P[j, ix, 1] - half[k, 1] - half[j, 1] - 0.2
        P[k, (parent[k] < 0) & rest[k], 1] = -half[k, 1]
    pair = list(itertools.combinations(range(K), 2))
    constraints = []
    for i, j in pair:
        h = half[i] + half[j]
        D = P[i] - P[j]
        # Exact interval in which linear interpolation overlaps on both axes.
        A = D[:-1, :2]
        B = D[1:, :2]
        step = B - A
        step = np.where(abs(step) < 1e-7, 1e-7, step)
        lo = (-h[:2] - [0.38, 0.04] - A) / step
        hi = (h[:2] + [0.38, 0.04] - A) / step
        overlap = np.maximum(0, np.minimum(lo, hi).max(1)) < np.minimum(
            1, np.maximum(lo, hi).min(1)
        )
        active = np.r_[overlap, False] | np.r_[False, overlap]
        for a, b in intervals(active):
            visibility = good[i, a:b].mean() - good[j, a:b].mean()
            delta = np.median(D[a:b, 2])
            if abs(visibility) > 0.08:
                delta = -visibility
            if hidden[i, a:b].any():
                delta = 1
            if hidden[j, a:b].any():
                delta = -1
            sign = 1 if delta > 0 else -1
            constraints.append((a, b, i, j, sign, h[2] + 0.52))
    reference = P[:, :, 2].copy()
    for epoch in range(75):
        z = P[:, :, 2]
        if epoch < 65:
            z[:] = 0.968 * smooth(z.T, 1.42).T + 0.032 * reference
        for i, j in pair:
            for k, l in ((i, j), (j, i)):
                ix = parent[k] == l
                if ix.any():
                    radius = half[l, 2] + 0.35 * half[k, 2]
                    z[k, ix] = z[l, ix] + np.clip(z[k, ix] - z[l, ix], -radius, radius)
        for a, b, i, j, sign, dist in constraints:
            push = np.maximum(0, dist - sign * (z[i, a:b] - z[j, a:b])) * sign
            frac = half[j, 0] ** 3 / (half[i, 0] ** 3 + half[j, 0] ** 3)
            z[i, a:b] += frac * push
            z[j, a:b] -= (1 - frac) * push
    meta = []
    report = []
    for k, (_, v, f, c, R, s, a, p) in enumerate(pr):
        world = local[k][None] + P[k, :, None]
        X = (world @ C.T + [0, origin, 0]).astype("f")
        idx = np.where(good[k])[0]
        anchor = int(idx[np.argmax(obs[k][0][idx, 4])])
        np.savez(
            o / f"object{k}.npz",
            xyz=X,
            tri=f,
            color=c,
            R=np.tile(C @ rotations[k], (n, 1, 1)),
            center=X.mean(1),
            visible=good[k],
        )
        meta.append(
            dict(
                group=k,
                mode="rigid",
                parent=-1,
                turn=False,
                mesh=str(p),
                raw=a["path"],
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                anchor=anchor,
                faces=len(f),
                vertices=len(v),
            )
        )
        report.append(
            dict(
                rest=int(rest[k].sum()),
                on_body=int((parent[k] >= 0).sum()),
                scale=float(s * np.exp(q[k, 6])),
                pose_correction=q[k].tolist(),
            )
        )
    save(o / "scene.json", meta)
    save(
        o / "support.json",
        dict(
            camera=C.tolist(),
            origin=origin,
            solver="sim3_joint",
            cost=float(sol.cost),
            objects=report,
        ),
    )
    np.savez(
        o / "contact.npz",
        parent=parent,
        rest=rest,
        centers=P,
        half=half,
        hidden=hidden,
        visible=good,
    )
    print(report, flush=True)


if __name__ == "__main__":
    solve(next(iter(read("jobs.json"))))
