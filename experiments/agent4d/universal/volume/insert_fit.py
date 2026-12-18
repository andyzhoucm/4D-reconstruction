"""Fit a swept descent through the measured aperture in a shared support frame."""

from measure import *
from register import box_frame
from critic import save
from scipy.ndimage import distance_transform_edt


def run(name):
    d, t, o, n = inputs(name)
    A = data(o)
    modes = read(o / "motion.json")
    db = np.load(o / "observed.npz")
    kids = [k for k, m in enumerate(modes) if m["tool"] == "insert"]
    host = max(
        (j for j in range(len(A)) if j not in kids),
        key=lambda j: np.median(db[f"stats{j}"][:, 4]),
    )
    base = A[host]
    st, ok, r, M, S = observations(db, host)
    ref = int(np.argmin(np.linalg.norm(r - np.median(r, 0), axis=1)))
    V = base["xyz"][ref]
    C = box_frame(V, base["tri"])
    center = extent(V @ C)[0] @ C.T
    u = (V - center) @ C
    center[:2] += np.median(r[:, :2], axis=0) - extent(V)[0][:2]
    size = np.ptp(u, 0)
    pixel = 340 / size.max()
    w = u[:, [0, 2, 1]].copy()
    w[:, :2] = w[:, :2] * pixel + 200
    floor = raster([(w, base["tri"], base["color"])], (400, 400))[2]
    bottom = np.isfinite(floor) & (floor > u[:, 1].max() - 0.16 * size[1])
    delta = distance_transform_edt(bottom)
    yy, xx = np.unravel_index(delta.argmax(), delta.shape)
    centerline = (np.array([xx, yy]) - 200) / pixel
    radius = delta.max() / pixel
    assert radius > size.max() * 0.08
    rim = np.median(u[u[:, 1] < np.percentile(u[:, 1], 10), 1])
    ground = np.max(u[:, 1])
    pad = 0.25
    base["xyz"][:] = u @ C.T + center
    base["R"][:] = base["R"][ref]
    base["center"][:] = center
    objects = []
    for k in kids:
        a = A[k]
        st, ok, rect, m, s = observations(db, k)
        strong = st[:, 4] > 0.50 * np.percentile(st[ok, 4], 85)
        seen = np.flatnonzero(strong)
        i = seen[np.argmax(st[seen, 4])]
        assert len(seen) > 4 and seen[-1] < n - 1
        U = box_frame(a["xyz"][i], a["tri"])
        v = a["xyz"][i] @ U
        v -= extent(v)[0]
        v *= min(1.0, radius * 1.64 / np.ptp(v[:, [0, 2]], 0).max())
        objects.append((int(seen[-1]), k, v, rect, st, ok, i, U))
    objects.sort(key=lambda a: a[0])
    total = sum(np.ptp(a[2][:, 1]) for a in objects)
    scale = min(1.0, 0.91 * (ground - rim) / total)
    zseat = ground
    stack = np.zeros(3)
    placed = []
    anchors = {}
    for end, k, v, rect, st, ok, i, U in objects[::-1]:
        half = np.ptp(v * scale, 0) * 0.5
        if not anchors:
            area = st[: max(3, end // 2), 4]
            idx = np.where(area >= 0.86 * np.max(area))[0]
            x0 = np.median(rect[idx, :2], 0)
            p = np.linalg.solve(
                C[:2, [0, 2]], x0 - center[:2] - C[:2, 1] * (ground - half[1])
            )
            stack = np.array([p[0], ground, p[1]])
        stack[1] -= half[1] + pad
        anchors[k] = stack.copy()
        stack[1] -= half[1] + pad
    for end, k, v, rect, st, ok, i, U in objects:
        a = A[k]
        v = v * scale
        half = np.ptp(v, 0) * 0.5
        xx, zz = centerline
        loc = tuple(np.rint(centerline * pixel + 200).astype(int))
        x, z = loc
        dx, dz = np.ceil(half[[0, 2]] * pixel).astype(int) + 1
        patch = floor[z - dz : z + dz + 1, x - dx : x + dx + 1]
        assert np.isfinite(patch).all() and np.min(patch) > rim + total * scale
        if not placed:
            zseat = np.min(patch)
        destination = np.array([xx, zseat - half[1] - pad, zz])
        zseat = destination[1] - half[1] - pad
        # Infer the transition from disappearance near the mouth, not the final
        # mask fragment, which may be a reflection or a view through the rear.
        enter = np.array([xx, rim - half[1] - 1.4, zz])
        above = (C @ enter + center)[:2]
        path = rect[:, :2]
        band = np.flatnonzero(
            ok & (np.arange(n) <= end) & (abs(path[:, 0] - above[0]) < radius * 0.8)
        )
        if not len(band):
            raise ValueError("no evidence of mouth crossing")
        start = int(band[np.argmin(abs(path[band, 0] - above[0]) > radius * 0.35)])
        rise = np.where(
            ok[:start]
            & (
                path[:start, 1]
                < np.median(path[: max(3, start // 4), 1]) - half[1] * 0.29
            )
        )[0]
        lift = max(0, int(rise[0]) - 2) if len(rise) else max(0, start - 6)
        x0 = np.median(path[: max(1, lift)], 0)
        rest = anchors[k]
        P = np.tile(rest, (n, 1))
        for j in range(lift, start):
            r = np.clip((j - lift) / max(1, start - lift), 0, 1)
            D = (1 - r) * rest[2] + r * zz
            xy = np.linalg.solve(C[:2, :2], path[j] - center[:2] - C[:2, 2] * D)
            P[j] = [xy[0], min(xy[1], rest[1]), D]
            if abs(xy[0] - xx) < radius + half[0] + 12:
                P[j, 1] = min(P[j, 1], enter[1])
        for j in range(start, end + 1):
            pos = (path[j] - above) @ C[:2, 1] / (C[:2, 1] @ C[:2, 1])
            P[j] = enter
            P[j, 1] += np.clip(pos, -half[1] * 0.7, half[1] * 1.32)
        if start > lift:
            P[lift : start + 1] = smooth(P[lift : start + 1], 1.1)
            cut = np.abs(P[lift:start, 0] - xx) < radius + half[0] + 11
            P[lift:start, 1][cut] = np.minimum(P[lift:start, 1][cut], enter[1])
        duration = np.clip(round(np.sqrt(2 * (destination[1] - P[end, 1]) / 5)), 3, 10)
        finish = min(n - 1, end + duration)
        tau = np.linspace(0, 1, finish - end + 1)
        P[end : finish + 1] = P[end] + (destination - P[end]) * tau[:, None] ** 1.6
        P[finish:] = destination
        P[:start, 1] = np.minimum(P[:start, 1], rest[1])
        P[start:, [0, 2]] = centerline
        # Complete the lateral alignment during approach, while still above rim.
        j0 = max(lift, start - 10)
        align = np.linspace(0, 1, start - j0 + 1)[:, None] ** 1.3
        P[j0 : start + 1, 0:3:2] = (1 - align) * P[
            j0 : start + 1, 0:3:2
        ] + align * centerline
        P[lift : end + 1] = smooth(P[lift : end + 1], 1.25)
        # Preserve the originally supported order, including hidden lower objects.
        placed.append(
            dict(
                index=k,
                entry=start,
                release=end,
                settled=int(finish),
                bottom=float(destination[1] + half[1]),
                top=float(destination[1] - half[1]),
                upper_clearance=float(destination[1] - half[1] - rim),
            )
        )
        stack[1] = rest[1] - half[1]
        a["xyz"] = ((P[:, None] + v[None]) @ C.T + center).astype("f")
        a["R"][:] = C @ U.T @ a["R"][i]
        a["center"] = P @ C.T + center
    assert min(i["upper_clearance"] for i in placed) > 0
    for k, a in enumerate(A):
        np.savez(o / f"object{k}.npz", **a)
    save(
        o / "aperture.json",
        dict(
            host=host,
            frame=C.tolist(),
            center=center.tolist(),
            opening=centerline.tolist(),
            radius=float(radius),
            rim=float(rim),
            placed=placed,
        ),
    )
    print(placed, flush=True)


if __name__ == "__main__":
    run(next(iter(read("jobs.json"))))
