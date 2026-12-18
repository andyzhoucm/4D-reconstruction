import numpy as np, cv2
from common import unit
from scipy.sparse import diags


def surface_completion(v, f, agg, albedo, confidence, alpha, normal, area):
    # Partition the mesh at creases. Never diffuse across close, opposite
    # walls, which a Euclidean nearest-neighbour filter can mix together.
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse import coo_matrix

    n = len(v)
    ns = unit(agg @ normal)
    edge = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    x, y = edge.T
    keep = ((ns[x] * ns[y]).sum(1) > 0.90) & (
        np.linalg.norm(v[x] - v[y], axis=1) < 0.23 * max(np.ptp(v, 0))
    )
    x = x[keep]
    y = y[keep]
    adj = coo_matrix((np.ones(len(x), "f"), (x, y)), shape=(n, n)).tocsr()
    adj = adj + adj.T
    _, labels = connected_components(adj, directed=False)
    W = diags(1 / np.maximum(adj.sum(1).A1, 1)) @ adj
    w = np.clip(confidence.sum(1) * 1.25, 0, 1)
    seen = np.maximum(w, np.clip(2.4 * (agg @ alpha.mean(1)), 0, 1))
    near = seen.copy()
    for _ in range(3):
        near = np.maximum(near, 0.77 * (W @ near))
    target = albedo.copy()
    counts = np.bincount(labels)

    # For an unmeasured area use a robust material estimate from that same
    # connected smooth surface. Retain distinctive small parts on mixed meshes.
    def dominant(values):
        med = np.median(values, 0)
        for r in [70.0, 40.0, 24.0]:
            wt = 1 / (1 + (np.linalg.norm(values - med, axis=1) / r) ** 3)
            med = np.average(values, axis=0, weights=wt)
        return med

    for k in np.flatnonzero(counts > max(38, n * 0.009)):
        ids = np.where(labels == k)[0]
        weak = ids[seen[ids] < 0.28]
        if len(weak) < 10:
            continue
        evidence = ids[seen[ids] > 0.58]
        colors = albedo[ids]
        mode = dominant(colors)
        strength = np.mean(np.linalg.norm(colors - mode, axis=1) < 53)
        if strength < 0.47:
            # Distinct dark/light or coloured parts on a single smoothly
            # connected object should not collapse to the same neutral grey.
            # Denoise local colour modes and keep boundaries between materials.
            from scipy.spatial import cKDTree

            h = np.ptp(v, 0).max()
            features = np.c_[v[ids] / h, 0.11 * ns[ids], 0.15 * colors / 125]
            near_ids = cKDTree(features).query(features, k=min(72, len(ids)))[1]
            local = np.median(colors[near_ids], axis=1)
            target[ids] = 0.12 * colors + 0.88 * local
            continue
        if len(evidence) > 0.19 * len(ids):
            obs = dominant(albedo[evidence])
            if np.linalg.norm(obs - mode) < 53:
                mode = 0.3 * mode + 0.7 * obs
        flat = np.linalg.norm(np.mean(ns[ids], axis=0))
        amount = np.clip((strength - 0.39) * 2.6 + 0.2 * flat, 0, 1)
        target[ids] += amount * (mode - target[ids])
    # Avoid mottling on occluded islands split by noisy tessellation.
    isolated = (counts[labels] < max(38, n * 0.009)) & (seen < 0.05)
    if isolated.any():
        from scipy.spatial import cKDTree

        idx = cKDTree(np.c_[v / np.ptp(v, 0).max(), 0.15 * ns]).query(
            np.c_[v[isolated] / np.ptp(v, 0).max(), 0.15 * ns[isolated]], k=min(64, n)
        )[1]
        target[isolated] = np.median(albedo[idx], axis=1)
    mix = np.clip(1 - 1.5 * seen, 0, 1) * np.clip(1 - 0.43 * near, 0, 1)
    result = albedo + (target - albedo) * mix[:, None]
    gate = (adj.sum(1).A1 > 0)[:, None]
    for _ in range(6):
        delta = W @ result - result
        result += (
            0.56
            * delta
            * gate
            * (1 - seen[:, None]) ** 2
            / (1 + (np.linalg.norm(delta, axis=1, keepdims=True) / 36) ** 2)
        )
    return result.astype("f"), dict(
        unsupported=float((seen < 0.12).mean()),
        adjusted=float((np.linalg.norm(result - albedo, axis=1) > 12).mean()),
    )


def reject_glare(source, guide, valid):
    # Suppress spatially isolated specular peaks relative to the persistent
    # multi-view color. Keep coherent strokes with a stable chromatic surround.
    S = source.astype("f")
    G = guide.astype("f")
    y = S.mean(2)
    base = G.mean(2)
    peak = y - cv2.medianBlur(y, 5)
    sat = S.max(2) - S.min(2)
    positive = np.clip((y - base - 18) / 35, 0, 1)
    neutral = np.clip((65 - sat) / 45, 0, 1)
    strong = np.clip((peak - 5) / 21, 0, 1)
    pale = np.clip((G.min(2) - 68) / 53, 0, 1)
    outlier = positive * neutral * np.maximum(strong, pale)
    z = cv2.GaussianBlur(cv2.dilate(outlier, np.ones((3, 3), "uint8")), (3, 3), 0.58)
    strength = np.maximum(outlier, z * np.clip((y - base) / 18, 0, 1)) * (valid > 0)
    corrected = S + (G - S) * strength[:, :, None]
    return np.clip(corrected, 0, 255).astype("uint8")
