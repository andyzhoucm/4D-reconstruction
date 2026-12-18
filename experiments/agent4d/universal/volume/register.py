"""Estimate a canonical frame, then register a moving assembly by dynamic programming."""

from measure import *
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize


def axis_rotation(x, axis="y"):
    return Rotation.from_euler(axis, x, degrees=True).as_matrix()


def box_frame(v, f):
    # Robust orthogonal frame from area-weighted face normals, no category template.
    a, b, c = v[f].transpose(1, 0, 2)
    N = np.cross(b - a, c - a)
    w = np.linalg.norm(N, axis=1)
    w /= max(1e-9, w.sum())
    N = unit(N)
    largest = np.argsort(w)[-350:]
    starts = N[largest]
    n = starts[np.argmax(w @ ((N @ starts.T) ** 12))]
    W = w * (1 - (N @ n) ** 2) ** 3
    m = starts[np.argmax(W @ ((N @ starts.T) ** 12))]
    b = unit(np.cross(n, m))
    R = np.column_stack([n, np.cross(b, n), b])
    for _ in range(9):
        H = N @ R
        Q = N.T @ ((H**5) * w[:, None])
        R = ortho(Q[None])[0]
    import itertools

    scores = []
    for perm in itertools.permutations(range(3)):
        U = R[:, perm].copy()
        U *= np.where(np.diag(U) < 0, -1, 1)
        if np.linalg.det(U) > 0:
            scores.append((np.trace(U), U))
    return max(scores, key=lambda v: v[0])[1]
