from measure import *
from critic import save
from scipy.ndimage import maximum_filter1d, minimum_filter1d, binary_closing
from scipy.optimize import minimize
from itertools import combinations


def spans(b):
    return np.flatnonzero(np.diff(np.r_[False, b, False])).reshape(-1, 2)


def solve(name):
    d, t, o, n = inputs(name)
    A = data(o)
    s = read(o / "support.json")
    C = np.array(s["camera"])
    origin = np.array([0, s["origin"], 0])
    q = dict(np.load(o / "contact.npz"))
    P = q["centers"].copy()
    h = q["half"]
    K = len(P)
    visible = q["visible"]
    local = [(a["xyz"][0] - origin) @ C - p[0] for a, p in zip(A, P)]
    # Build a single pose variable per dwell, with a robust observed image locus.
    states = []
    block = np.full((K, n), -1, int)
    for k, p in enumerate(P):
        scale = 2 * h[k, 0]
        u = median_filter(p[:, :2], size=(5, 1))
        width = maximum_filter1d(u, 7, axis=0) - minimum_filter1d(u, 7, axis=0)
        stable = np.linalg.norm(width, axis=1) < 0.35 * scale
        for l, r in spans(~stable):
            if (
                l
                and r < n
                and np.linalg.norm(u[l - 1] - u[r]) < 0.46 * scale
                and r - l < 0.08 * n
            ):
                stable[l:r] = True
        for a, b in spans(stable):
            if b - a < 5:
                continue
            x = np.median(p[a:b], axis=0)
            parent = np.bincount(q["parent"][k, a:b] + 1).argmax() - 1
            if parent < 0:
                x[1] = -h[k, 1]
            block[k, a:b] = len(states)
            states.append((k, a, b, x, parent))
    m = len(states)
    z = np.array([r[3][2] for r in states])
    z0 = z.copy()
    w = np.array([h[k, 0] ** 2 * (b - a) ** 0.5 for k, a, b, _, _ in states])
    w /= np.mean(w)
    rows = []
    rhs = []
    for i, j in combinations(range(m), 2):
        k, a, b, x, p = states[i]
        l, u, v, y, r = states[j]
        lo = max(a, u)
        hi = min(b, v)
        if hi <= lo or k == l:
            continue
        axis = np.eye(m)[i] - np.eye(m)[j]
        if p == l or r == k:
            base = l if p == l else k
            rows.extend([axis, -axis])
            rhs.extend([-h[base, 2] * 0.87] * 2)
        elif (np.abs(x[:2] - y[:2]) < h[k, :2] + h[l, :2] + [0.25, 0.005]).all():
            sign = np.sign(np.median(P[k, lo:hi, 2] - P[l, lo:hi, 2])) or 1
            rows.append(axis * sign)
            rhs.append(h[k, 2] + h[l, 2] + 0.45)
    if rows:
        B = np.array(rows)
        rhs = np.array(rhs)
        sol = minimize(
            lambda v: np.sum(w * (v - z0) ** 2),
            z,
            jac=lambda v: 2 * w * (v - z0),
            method="SLSQP",
            constraints={
                "type": "ineq",
                "fun": lambda v: B @ v - rhs,
                "jac": lambda v: B,
            },
            options=dict(maxiter=400),
        )
        print("feasible", sol.success, np.min(B @ sol.x - rhs), flush=True)
        z = sol.x
    for idx, (k, a, b, x, parent) in enumerate(states):
        x[2] = z[idx]
        P[k, a:b] = x
        q["parent"][k, a:b] = parent
        print(k, a, b, x.round(1), parent, flush=True)
    # Never distribute a moving body's collision impulse into a resting pose.
    for k, p in enumerate(P):
        for a, b in spans(block[k] < 0):
            if a == 0:
                p[:b] = p[b]
                continue
            if b == n:
                p[a:] = p[a - 1]
                continue
            x = p[a - 1].copy()
            y = p[b].copy()
            u = np.linspace(0, 1, b - a + 2)[1:-1, None]
            curve = x + (y - x) * (0.5 - 0.5 * np.cos(np.pi * u))
            # Interpolate only the unobserved part of a transfer. Keep measured lift.
            weights = 0.68 * visible[k, a:b, None] * np.sin(np.pi * u)
            curve[:, :2] += weights * (p[a:b, :2] - curve[:, :2])
            p[a:b] = curve
            p[a:b, 1] = np.minimum(p[a:b, 1], -h[k, 1])
            q["parent"][k, a:b] = -1
    # Conservative swept bounds. Where depth ordering must change, clear the
    # obstacle before traversing it. Fixed pose variables cannot be touched.
    for _ in range(3):
        for k, p in enumerate(P):
            for a, b in spans(block[k] < 0):
                limits = p[a:b, 1].copy()
                for j, y in enumerate(P):
                    if k == j:
                        continue
                    D = p - y
                    hh = h[k] + h[j]
                    idx = np.arange(a, b)
                    for shift in (-1, 0, 1):
                        u = np.clip(idx + shift, 0, n - 1)
                        front = (np.abs(D[u][:, [0, 2]]) < hh[[0, 2]] + 0.35).all(1)
                        valid = front & (block[j, idx] >= 0)
                        limits[valid] = np.minimum(
                            limits[valid], y[idx[valid], 1] - hh[1] - 0.04
                        )
                for _ in range(6):
                    p[a:b, 1] = np.minimum(limits, smooth(p[:, 1], 0.82)[a:b])
    q["rest"] = block >= 0
    q["centers"] = P
    for k, a in enumerate(A):
        a["xyz"] = ((local[k][None] + P[k, :, None]) @ C.T + origin).astype("f")
        a["center"] = a["xyz"].mean(1)
        np.savez(o / f"object{k}.npz", **a)
    np.savez(o / "contact.npz", **q)
    save(
        o / "rest.json",
        dict(
            intervals=[[int(k), int(a), int(b)] for k, a, b, x, p in states],
            max_drift=float(
                max(np.ptp(P[k, a:b], 0).max() for k, a, b, x, p in states)
            ),
        ),
    )


if __name__ == "__main__":
    solve(next(iter(read("jobs.json"))))
