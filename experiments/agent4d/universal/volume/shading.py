from film import *


def continuous_normals(v, f):
    # Smooth shading across shallow facets without changing geometry, creases
    # or connectivity. The filter lives in object space and rotates with it.
    from scipy.spatial import cKDTree

    n = normals(v, f).astype("f")
    scale = np.ptp(v, axis=0).max()
    tree = cKDTree(v)
    out = n.copy()
    for ids in np.array_split(np.arange(len(n)), 40):
        dist, j = tree.query(v[ids], k=320)
        cos = (n[ids, None] * n[j]).sum(2)
        wt = np.exp(-0.5 * (dist / (scale * 0.078)) ** 2) * np.clip(
            (cos - 0.84) / 0.10, 0, 1
        )
        # Local tangent regression avoids bias toward densely tessellated edges.
        delta = (v[j] - v[ids, None]) / scale
        tangent = delta - (delta * n[ids, None]).sum(2, keepdims=True) * n[ids, None]
        X = np.concatenate([np.ones((*j.shape, 1)), tangent], axis=2)
        A = (X * wt[:, :, None]).transpose(0, 2, 1)
        mat = A @ X + np.eye(4) * 0.00015
        pred = np.linalg.solve(mat, A @ n[j])[:, 0]
        out[ids] = unit(pred)
    return out
