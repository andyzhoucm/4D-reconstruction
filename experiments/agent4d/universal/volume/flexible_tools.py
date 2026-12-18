"""Deterministic tools for deformable mesh recovery. No model-generated code."""

from repair_plan import learn
from atlas import *
from critic import save
from scipy.ndimage import maximum_filter1d, median_filter, gaussian_filter1d
from scipy.spatial import cKDTree


def neural_smooth(o, k, features, y, ids):
    # Learn a low-frequency residual field. Hold out measurements, never
    # mark occlusion as observed geometry or as a target of zero size.
    tr = ids[np.arange(len(ids)) % 5 != 2]
    te = np.setdiff1d(ids, tr)
    if len(tr) < 5 or not len(te):
        return smooth(y, 1.0)
    scale = np.maximum(1, np.std(y[tr], 0))
    mu = y[tr].mean(0)
    infer, state = learn(features, (y - mu) / scale, tr)
    pred = infer(features) * scale + mu
    err = np.mean(np.abs(pred[te] - y[te]), 0)
    naive = np.mean(np.abs(y[te] - mu), 0)
    use = err < naive
    np.savez(
        o / f"field{k}.npz",
        **state,
        train=tr,
        validation=te,
        residual=err,
        constant=naive,
        used=use,
        scale=scale,
        target_mean=mu,
    )
    base = np.array([np.interp(np.arange(len(y)), ids, b[ids]) for b in y.T]).T
    return np.where(use, pred, smooth(base, 0.9))


def depth_limit(a, b, front, hide=None):
    X = a["xyz"]
    Y = b["xyz"]
    n = len(X)
    z0 = X[:, :, 2].mean(1)
    limits = np.full(n, -1e5)
    for i in range(n):
        v = Y[i].copy()
        if not front:
            v[:, 2] *= -1
        depth = raster([(v, b["tri"], b["color"])])[2]
        z = cv2.erode(depth, np.ones((5, 5), "uint8"))
        p = X[i]
        x, y = np.rint(p[:, :2]).astype(int).T
        rel = p[:, 2] - z0[i]
        up = z[y.clip(0, 479), x.clip(0, 639)]
        valid = np.isfinite(up) & (up < 1e6)
        if valid.any():
            limits[i] = np.max((rel * (1 if front else -1) - up)[valid]) + 1.6
    sign = -1 if front else 1
    base = z0 * sign
    target = np.maximum(base, limits)
    # Smooth constrained depth while keeping the object in its proper layer.
    for _ in range(18):
        target = np.maximum(limits, 0.91 * smooth(target, 1) + 0.09 * base)
    X[:, :, 2] += (sign * target - z0)[:, None]
