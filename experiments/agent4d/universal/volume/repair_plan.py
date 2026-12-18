"""Plan-conditioned 4D correction. Mask fitting and validation use a fixed camera."""

from atlas import *
from scipy.ndimage import maximum_filter1d, gaussian_filter1d
from scipy.spatial import cKDTree
from critic import save


def learn(x, y, split):
    # A two-hidden-layer residual MLP. No clip key, frame lookup or class feature.
    rng = np.random.default_rng(123)
    mu = x[split].mean(0)
    std = x[split].std(0).clip(0.12)
    x = np.clip((x - mu) / std, -3, 3)
    mats = [
        rng.normal(0, np.sqrt(1.0 / p), (p + 1, q))
        for p, q in [(x.shape[1], 32), (32, 24), (24, y.shape[1])]
    ]
    m = [np.zeros_like(w) for w in mats]
    z = [w.copy() for w in m]

    def bias(x):
        return np.column_stack((x, np.ones(len(x))))

    def forward(x):
        a = bias(x)
        b = bias(np.tanh(a @ mats[0]))
        c = bias(np.tanh(b @ mats[1]))
        return a, b, c, c @ mats[2]

    for it in range(1, 241):
        ix = rng.choice(split, min(len(split), 384), replace=False)
        a, b, c, p = forward(x[ix])
        de = np.clip(p - y[ix], -0.4, 0.4) / len(p)
        dc = (de @ mats[2][:-1].T) * (1 - c[:, :-1] ** 2)
        db = (dc @ mats[1][:-1].T) * (1 - b[:, :-1] ** 2)
        for j, gr in enumerate([a.T @ db, b.T @ dc, c.T @ de]):
            gr += 0.0002 * mats[j]
            m[j] = 0.9 * m[j] + 0.1 * gr
            z[j] = 0.999 * z[j] + 0.001 * gr**2
            mats[j] -= (
                0.006
                * m[j]
                / (1 - 0.9**it)
                / (np.sqrt(z[j] / (1 - 0.999**it)) + 1.0e-7)
            )

    def infer(a):
        return forward(np.clip((a - mu) / std, -3, 3))[-1]

    return infer, dict(mu=mu, std=std, w0=mats[0], w1=mats[1], w2=mats[2])
