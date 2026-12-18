"""Infer off-support intervals independently from image motion and silhouette."""

from common import *
from scipy.ndimage import maximum_filter1d, minimum_filter1d


def recover(d, obs, C, o):
    signals = []
    for k, (st, ok, r, M, S) in enumerate(obs):
        n = len(ok)
        size = np.percentile(st[ok, 3], 77)
        shape = ok & (st[:, 3] > 0.75 * size) & (st[:, 3] < 1.15 * size)
        bottom = interpolate((st[:, 1] + st[:, 3]).copy(), shape)
        bottom = smooth(median_filter(bottom, 3), 0.78)
        span = max(13, round(2 * np.sqrt(n)))
        envelope = minimum_filter1d(
            maximum_filter1d(bottom, span, mode="nearest"), span, mode="nearest"
        )
        # A temporary decrease in the image-space base coordinate alone
        # could be due to occlusion. Verify upward and downward material flow.
        flow = np.zeros(n)
        plane_flow = np.zeros((n, 2))
        for i in range(n - 1):
            y, x = np.where(M[i] == 255)
            if len(y) < 20:
                continue
            f = np.load(d / "flow" / f"{i:04}.npy", mmap_mode="r")
            step = max(1, len(x) // 300)
            y, x = y[::step], x[::step]
            v = f[0, y, x].astype(float)
            a, b = np.rint(np.c_[x, y] + v).astype(int).T
            a = a.clip(0, 639)
            b = b.clip(0, 479)
            keep = (M[i + 1][b, a] == 255) & (
                np.linalg.norm(f[1, b, a] + v, axis=1) < 2.5
            )
            if keep.sum() >= 8:
                plane_flow[i + 1] = np.median(v[keep], axis=0)
                flow[i + 1] = plane_flow[i + 1, 1]
        np.save(o / f"flow{k}.npy", plane_flow)
        raw = np.maximum(0, envelope - bottom)
        free = raw > max(2.5, 0.027 * size)
        lift = np.zeros(n)
        for a, b in np.flatnonzero(np.diff(np.r_[False, free, False])).reshape(-1, 2):
            peak = a + int(np.argmax(raw[a:b]))
            if raw[peak] < 0.08 * size or b - a < 3 or shape[a:b].mean() < 0.6:
                continue
            up = -flow[max(a - 3, 0) : peak + 1].sum()
            down = flow[peak + 1 : b + 4].sum()
            if min(up, down) < raw[peak] * 0.28:
                continue
            height = raw[a:b] / C[1, 1]
            lift[a:b] = height
        lift = smooth(lift, 0.65)
        lift[lift < 0.01 * size] = 0.0
        signals.append(lift)
    result = np.stack(signals, axis=1)
    np.save(o / "lift.npy", result)
    print(
        "detached frames",
        np.sum(result > 0, axis=0),
        "max heights",
        result.max(0),
        flush=True,
    )
    return result
