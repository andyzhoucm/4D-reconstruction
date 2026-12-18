from measure import *
from critic import save
from scipy.optimize import minimize
from scipy.ndimage import median_filter


def spans(x):
    return np.flatnonzero(np.diff(np.r_[False, x, False])).reshape(-1, 2)


def optimize(path, others, h):
    m = len(path)
    n = m - 2
    E = np.eye(m)
    H = E[1:-1]
    base = path.copy()
    base[1:-1] = 0
    D = np.diff(E, axis=0)
    B = np.diff(np.vstack([E[:1], E, E[-1:]]), 2, axis=0)
    target = median_filter(path, size=(3, 1), mode="nearest")
    target[1:-1] = smooth(target, 1.05)[1:-1]
    L = 0.28 * D.T @ D + 5 * B.T @ B + 0.065 * E

    def obj(x):
        p = base + H.T @ x.reshape(n, 3)
        return float((p * (L @ p)).sum() - 0.13 * (p * target).sum()), (
            2 * H @ (L @ p - 0.065 * target)
        ).ravel()

    ix = np.arange(1, (m - 1) * 6) / 6
    F = np.maximum(0, 1 - abs(ix[:, None] - np.arange(m)))
    M = F @ H.T
    bias = F @ base
    obstacles = np.stack([F @ p for p, _ in others])
    dims = np.array([q for _, q in others])[:, None, :] + h + 0.012

    def delta(x):
        return (M @ x.reshape(n, 3) + bias)[None] - obstacles

    def cons(x):
        return (np.abs(delta(x)) - dims).max(2).ravel()

    def jac(x):
        q = delta(x)
        k = np.argmax(abs(q) - dims, axis=2)
        return (
            M[None, :, :, None] * (np.eye(3)[k] * np.sign(q))[:, :, None, :]
        ).reshape(-1, n * 3)

    bnds = [(None, None), (None, -float(h[1])), (None, None)] * n

    def attempt(seed):
        return minimize(
            obj,
            seed[1:-1].ravel(),
            method="SLSQP",
            jac=True,
            bounds=bnds,
            constraints={"type": "ineq", "fun": cons, "jac": jac},
            options=dict(ftol=0.0005, maxiter=120),
        )

    candidates = [attempt(path)]
    for dwell in [0.20, 0.34]:
        u = np.linspace(0, 1, m)[:, None]
        f = np.clip((u - dwell) / (1 - 2 * dwell), 0, 1)
        seed = path[:1] + (path[-1:] - path[:1]) * f
        peak = min(
            np.min(path[:, 1]),
            min(np.min(p[:, 1]) - q[1] - h[1] - 1 for p, q in others),
        )
        blend = np.minimum(1, np.minimum(u, 1 - u) / dwell).ravel()
        seed[:, 1] += blend * (peak - seed[:, 1])
        candidates.append(attempt(seed))
    sol = min((r for r in candidates if cons(r.x).min() > -0.005), key=lambda r: r.fun)
    result = base + H.T @ sol.x.reshape(n, 3)
    print("path", m, sol.success, round(float(cons(sol.x).min()), 4), flush=True)
    if cons(sol.x).min() < -0.005:
        raise ValueError("infeasible")
    return result


def regularize(name):
    d, t, o, n = inputs(name)
    A = data(o)
    report = []
    if (o / "contact.npz").exists():
        db = dict(np.load(o / "contact.npz"))
        P = db["centers"]
        rest = db["rest"]
        half = db["half"]
        s = read(o / "support.json")
        C = np.array(s["camera"])
        old = P.copy()
        for k, p in enumerate(P):
            for l, r in spans(~rest[k]):
                if l == 0 or r == n:
                    continue
                sl = slice(l - 1, r + 1)
                others = [
                    (y[sl], half[k] + half[j] - half[k])
                    for j, y in enumerate(P)
                    if j != k
                ]
                p[sl] = optimize(p[sl], others, half[k])
        assert np.array_equal(P[rest], old[rest])
        shifts = (P - old) @ C.T
        np.savez(o / "contact.npz", **db)
    else:
        shifts = []
        for k, a in enumerate(A):
            X = a["xyz"]
            p = X.mean(1).astype(float)
            # Outlier-resistant constant-acceleration fit. Preserve coherent turns.
            st = np.load(o / "observed.npz")[f"stats{k}"]
            strong = st[:, 4] > 0.40 * np.percentile(st[:, 4], 90)
            scale = np.median(np.ptp(X[:, :, :2], 1).max(1))
            D = np.diff(np.eye(n), 2, axis=0)
            v = p.copy()
            for _ in range(5):
                w = np.where(strong, 1.0, 0.32)[:, None] / np.hypot(
                    1.0, (p - v) / (0.07 * scale)
                )
                v = np.column_stack(
                    [
                        np.linalg.solve(
                            np.diag(w[:, j]) + r * D.T @ D, w[:, j] * p[:, j]
                        )
                        for j, r in enumerate([0.23, 0.23, 1.5])
                    ]
                )
            shifts.append(v - p)
    for k, (a, shift) in enumerate(zip(A, shifts)):
        x = a["xyz"]
        p = x.mean(1)
        p1 = p + shift

        def stats(y):
            return [
                round(float(np.linalg.norm(np.diff(y, j, axis=0), axis=1).max()), 3)
                for j in [1, 2]
            ]

        report.append(dict(before=stats(p), after=stats(p1)))
        a["xyz"] = (x + shift[:, None, :]).astype("f")
        a["center"] = p1
        np.savez(o / f"object{k}.npz", **a)
    save(o / "motion_checks.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    regularize(next(iter(read("jobs.json"))))
