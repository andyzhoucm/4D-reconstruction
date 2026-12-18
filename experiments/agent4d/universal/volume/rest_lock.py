from common import *
from scipy.ndimage import binary_closing, binary_dilation


def spans(x):
    return np.flatnonzero(np.diff(np.r_[False, x, False])).reshape(-1, 2)


def motion_blocks(o, obs, lift, P):
    frozen = np.zeros_like(lift, dtype=bool)
    blocks = []
    for k, (st, ok, r, M, S) in enumerate(obs):
        v = np.load(o / f"flow{k}.npy")
        size = np.median(st[ok, 2:4].max(1))
        acc = np.cumsum(v, axis=0)
        motion = np.zeros(len(P), bool)
        # Integrate coherent material flow. Matte changes due to occlusion
        # do not identify a moving object by themselves.
        for w in [3, 7, 13]:
            u = np.arange(len(P))
            a = (u - w // 2).clip(0)
            b = (u + w // 2).clip(max=len(P) - 1)
            disp = np.linalg.norm(acc[b] - acc[a], axis=1)
            motion |= disp > max(3.0, 0.044 * size, 0.50 * w)
        motion = binary_closing(motion, iterations=4) | (lift[:, k] > 0)
        for a, b in spans(motion):
            if b - a < 5 and not np.any(lift[a:b, k] > 0):
                motion[a:b] = False
        for a, b in spans(~motion):
            if b - a < 6:
                continue
            frozen[a:b, k] = True
            q = P[a:b, k]
            weight = st[a:b, 4]
            take = weight >= max(1, np.percentile(weight, 55))
            q[:] = np.median(q[take] if take.any() else q, axis=0)
            blocks.append((k, a, b))
    for k in range(P.shape[1]):
        flow = np.load(o / f"flow{k}.npy")
        for a, b in spans(~frozen[:, k]):
            if not a or b == len(P):
                continue
            p = P[:, k]
            x0 = p[a - 1].copy()
            x1 = p[b].copy()
            speed = np.linalg.norm(flow[a : b + 1], axis=1)
            u = np.cumsum(smooth(np.clip(speed, 0, 20) + 0.55, 1.4))
            u = u[:-1, None] / u[-1]
            line = x0 + u * (x1 - x0)
            # No support switching from a truncated silhouette alone.
            diff = p[a:b] - line
            p[a:b] = line + np.sin(np.pi * u) * np.clip(smooth(diff, 2), -10, 10) * 0.5
    np.save(o / "stationary.npy", frozen)
    return frozen, blocks


def reproject(V, locked, blocks):
    for k, a, b in blocks:
        V[a:b, k] = np.mean(V[a:b, k], axis=0)


def verify(V, blocks, o):
    drift = [float(np.ptp(V[a:b, k], axis=0).max()) for k, a, b in blocks]
    if max(drift, default=0) > 0.001:
        raise ValueError("rest constraint")
    (o / "rest.json").write_text(
        json.dumps(
            dict(
                blocks=[[int(q) for q in r] for r in blocks],
                max_drift=max(drift, default=0),
            )
        )
    )


def constrained(V, locked, blocks, support, dirs, pairs):
    from scipy.optimize import minimize
    from scipy.ndimage import binary_dilation

    # One scalar depth variable per rest segment, per-frame variables while moving.
    n, k = locked.shape
    idx = np.arange(n * k).reshape(n, k)
    for j, a, b in blocks:
        idx[a:b, j] = idx[a, j]
    _, idx = np.unique(idx.ravel(), return_inverse=True)
    idx = idx.reshape(n, k)
    L = idx.max() + 1
    A = np.eye(L)[idx]
    B = A.reshape(n * k, L)
    D = np.diff(A, axis=0).reshape(-1, L)
    J = np.diff(A, n=2, axis=0).reshape(-1, L)
    w = np.where(locked.ravel(), 1.0, 0.35)
    H = B.T @ (w[:, None] * B) + 6 * D.T @ D + 32 * J.T @ J
    b = B.T @ (V[:, :, 1].ravel() * w)
    target = np.linalg.solve(H, b)
    cons = {}
    for i, j in pairs:
        dx = V[:, j, 0] - V[:, i, 0]
        dz = V[:, j, 1] - V[:, i, 1]
        radius = support[i] + np.roll(support[j], len(dirs) // 2) + 2.5
        contact = (dx > -radius[len(dirs) // 2]) & (dx < radius[0])
        for a, c in spans(binary_dilation(contact, iterations=3)):
            side = 1 if np.median(dz[a:c]) > 0 else -1
            pick = side * dirs[:, 1] > 1e-4
            bound = (
                (radius[pick] - dx[:, None] * dirs[pick, 0]) / abs(dirs[pick, 1])
            ).min(1)
            for t in range(a, c):
                if not contact[t]:
                    continue
                key = (idx[t, j], idx[t, i]) if side == 1 else (idx[t, i], idx[t, j])
                need = bound[max(0, t - 1) : min(n, t + 2)].max()
                cons[key] = max(cons.get(key, -1e4), need)
    if cons:
        mat = np.array([np.eye(L)[a] - np.eye(L)[b] for a, b in cons])
        diff = np.array(list(cons.values())) - mat @ target
        G = np.linalg.solve(H, mat.T)
        K = mat @ G
        sol = minimize(
            lambda x: (0.5 * x @ K @ x - diff @ x, K @ x - diff),
            np.zeros(len(diff)),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0, None)] * len(diff),
            options=dict(maxiter=900, ftol=1.0e-13),
        )
        target += G @ sol.x
        print(
            "minimum support slack",
            float((mat @ target - np.array(list(cons.values()))).min()),
            flush=True,
        )
    V[:, :, 1] = target[idx]
    return V
