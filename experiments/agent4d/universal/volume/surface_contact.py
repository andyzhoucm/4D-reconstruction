"""Measure actual facing triangle envelopes. Condition broad, nearly planar
support patches on their common tangent, retaining the mesh's other features."""

from measure import *
from atlas import unit_normals
from critic import save
from scipy.spatial import ConvexHull


def level(v, f):
    half = np.ptp(v, 0) / 2
    cross = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    area = np.linalg.norm(cross, axis=1) / 2
    normal = unit(cross)
    cent = v[f].mean(1)
    cap = (abs(normal[:, 1]) > 0.91) & (abs(cent[:, 1]) > 0.63 * half[1])
    if area[cap].sum() < 0.85 * 4 * half[0] * half[2]:
        return v, False
    N = normal[cap] * np.sign(normal[cap, 1:2])
    w = area[cap]
    mean = unit(w @ N)
    for it in range(6):
        mean = unit((w * np.clip((N @ mean - 0.971) / 0.029, 0, 1)) @ N)
    axis = np.cross(mean, [0.0, 1.0, 0.0])
    r = rot(unit(axis) * np.arcsin(min(1, np.linalg.norm(axis))))
    v = v @ r.T
    v -= extent(v)[0]
    v *= half * 2 / np.ptp(v, 0)
    # Leave a finite transition band below each support patch. Capping
    # the upper/lower envelope is valid only on a wide measured flat face.
    for side in [-1, 1]:
        y = v[:, 1] * side
        dist = half[1] - y
        region = dist < 0.17 * half[1]
        if region.sum() < 12:
            continue
        footprint = ConvexHull(v[region][:, [0, 2]]).volume
        if footprint < 0.47 * 4 * half[0] * half[2]:
            continue
        width = np.clip(
            np.percentile(dist[region], 57), 0.024 * half[1], 0.092 * half[1]
        )
        u = np.clip((dist - width) / (0.11 * half[1]), 0, 1)
        # strictly monotone, preserves connectivity and avoids degenerate triangles
        v[:, 1] = side * (half[1] - dist * (0.00005 + 0.99995 * u * u * (3 - 2 * u)))
    return v, True


def envelope(v, a, scale, pivot, invert):
    q = v[:, [0, 2, 1]].copy()
    q[:, :2] = (q[:, :2] - pivot) * scale + 128
    if invert:
        q[:, 2] *= -1
    return raster([(q, a["tri"], a["color"])], (256, 256))[2]


def run(name):
    d, t, o, n = inputs(name)
    s = read(o / "support.json")
    C = np.array(s["camera"])
    origin = np.array([0, s["origin"], 0])
    q = dict(np.load(o / "contact.npz"))
    P = q["centers"]
    parent = q["parent"]
    half = q["half"]
    A = data(o)
    local = []
    changed = []
    for k, a in enumerate(A):
        v = (a["xyz"][0] - origin) @ C - P[k, 0]
        v, mode = level(v, a["tri"])
        local.append(v)
        changed.append(mode)
    P0 = P.copy()
    eps = 0.035
    for _ in range(len(A)):
        for k in range(len(A)):
            for j in np.unique(parent[k]):
                if j < 0:
                    continue
                mask = parent[k] == j
                P[k, mask, 1] = P[j, mask, 1] - half[k, 1] - half[j, 1] - eps
    for a in range(len(A)):
        for b in range(a):
            h = half[a] + half[b]
            D = P[a] - P[b]
            hit = (
                (abs(D[:, 0]) < h[0] + 0.5)
                & (abs(D[:, 2]) < h[2] + 0.5)
                & (abs(D[:, 1]) < h[1] + eps)
            )
            for l, m in ((a, b), (b, a)):
                ix = hit & (P[l, :, 1] < P[m, :, 1])
                P[l, ix, 1] = P[m, ix, 1] - h[1] - eps
    samples = []
    baseline = []
    for k, a in enumerate(A):
        X = local[k][None] + P[k, :, None]
        for i in np.flatnonzero((parent[k] >= 0) & q["rest"][k]):
            j = int(parent[k, i])
            pivot = P[k, i, [0, 2]]
            scale = 104.0 / max(half[k, [0, 2]])
            for src, dst in ((None, samples), (True, baseline)):

                def v(l):
                    return (A[l]["xyz"][i] - origin) @ C if src else local[l] + P[l, i]

                low = envelope(v(j), A[j], scale, pivot, False)
                high = envelope(v(k), a, scale, pivot, True)
                hit = np.isfinite(low) & np.isfinite(high)
                if not hit.any():
                    dst.append([k, j, i, 999.0, 999.0, 0.0])
                    continue
                gap = low[hit] + high[hit]
                dst.append(
                    [
                        k,
                        j,
                        int(i),
                        float(gap.min()),
                        float(np.median(gap)),
                        float(np.mean(gap < 0.15)),
                    ]
                )

    def stats(arr):
        x = np.array(arr)
        if not len(x):
            return {}
        return dict(
            contacts=len(x),
            highest_min_gap=float(x[:, 3].max()),
            median_gap=float(np.median(x[:, 4])),
            near_fraction=float(np.mean(x[:, 5])),
            missed=int((x[:, 3] > 0.15).sum()),
        )

    save(
        o / "surface_gap.json",
        dict(before=stats(baseline), after=stats(samples), leveled=changed),
    )
    np.savez(o / "patch_samples.npz", before=baseline, after=samples)
    print("measured contact", stats(baseline), stats(samples), flush=True)
    for k, a in enumerate(A):
        world = local[k][None] + P[k, :, None]
        a["xyz"] = (world @ C.T + origin).astype("f")
        a["center"] = a["xyz"].mean(1)
        np.savez(o / f"object{k}.npz", **a)
    np.savez(o / "contact.npz", **q)


if __name__ == "__main__":
    run(next(iter(read("jobs.json"))))
