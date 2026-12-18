from atlas import *
from scipy.ndimage import median_filter


def moves(d, n, center, w, h):
    x, y = center[:2]
    last = None
    flow = []
    prev = None
    for i in range(n):
        b = frame_rgb(d, i)
        gray = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
        if last is not None:
            pts = cv2.goodFeaturesToTrack(last, 350, 0.004, 4, mask=prev)
            row = np.zeros(3)
            if pts is not None:
                cur, ok, _ = cv2.calcOpticalFlowPyrLK(
                    last, gray, pts, None, winSize=(19, 19), maxLevel=3
                )
                v = (cur - pts)[:, 0]
                good = (
                    (ok[:, 0] > 0)
                    & (np.linalg.norm(v, axis=1) < w * 0.45)
                    & (abs(v[:, 0]) > w * 0.018)
                )
                if good.sum() >= 4:
                    med = np.median(v[good], axis=0)
                    sel = good & (np.linalg.norm(v - med, axis=1) < 0.04 * w)
                    if sel.sum() >= 3:
                        row = np.r_[med, np.median(pts[sel, 0, 0])]
            flow.append(row)
        else:
            patch = b[
                max(0, int(y - h * 0.25)) : int(y + h * 0.23),
                int(x - w * 0.28) : int(x + w * 0.28),
            ].astype(float)
            pix = np.median(patch.reshape(-1, 3), axis=0)
            ref = pix / pix.sum()
        unit = b.astype("f") / np.maximum(1, b.sum(2, keepdims=True))
        prev = ((np.linalg.norm(unit - ref, axis=2) < 0.102) & (b.mean(2) > 48)).astype(
            "uint8"
        ) * 255
        prev[: max(0, int(y - h * 2))] = 0
        prev[int(y + h * 0.7) :] = 0
        prev = cv2.erode(prev, np.ones((4, 4), "uint8"))
        last = gray
    f = np.vstack(([0, 0, 0], flow))
    dx = median_filter(f[:, 0], 3)
    from scipy.ndimage import label, binary_closing

    labels, count = label(binary_closing(abs(dx) > w * 0.012, iterations=2))
    for j in range(count):
        ids = np.where(labels == j + 1)[0]
        if abs(dx[ids].sum()) > w * 0.25:
            print(ids[0], ids[-1], dx[ids].sum().round(), f[ids, 2].round().astype(int))
    return f, dx, labels, count


from critic import save


def run(name, mode):
    d, t, o, n = inputs(name)
    a = data(o)[0]
    info = read(o / "scene.json")[0]
    st, ok, r, M, S = observations(np.load(o / "observed.npz"), 0)
    if mode == "spring":
        h = smooth(r[:, 3], 0.8)
        anchor = np.argmax(st[:, 4])
        v = a["xyz"][anchor].copy()
        v -= extent(v)[0]
        v[:, 1] /= np.ptp(v[:, 1])
        v[:, 1] -= 0.5
        V = np.tile(v, (n, 1, 1))
        V[:, :, 1] *= h[:, None]
        V[:, :, 1] += np.median(r[:, 1] + r[:, 3] / 2)
        V[:, :, 0] += smooth(r[:, 0], 1.4)[:, None]
        a["xyz"] = V
        a["R"][:] = a["R"][anchor]
        a["center"] = V.mean(1)
        np.savez(o / "object0.npz", **a)
        return
    c, s = extent(a["xyz"][0])
    w, h = s[:2]
    cv2.setNumThreads(1)
    flow, dx, _, _ = moves(d, n, c, w, h)
    from scipy.signal import find_peaks

    direction = np.sign(np.sum(dx)) or 1
    speed = smooth(np.maximum(0, dx * direction), 1.7)
    peaks = find_peaks(speed, distance=max(7, n // 22), prominence=w * 0.019)[0]
    events = []
    for peak in peaks:
        i = j = peak
        while i > 0 and speed[i] > w * 0.009:
            i -= 1
        while j < n - 1 and speed[j] > w * 0.009:
            j += 1
        if events and i <= events[-1][1]:
            continue
        if speed[i : j + 1].sum() > w * 0.28:
            events.append((i, j))
    assert events, "no packet motion"
    print("detected transfers", events, flush=True)
    v = a["xyz"][0].copy()
    axis = np.linalg.eigh(np.cov(v.T))[1][:, 0]
    axis *= np.sign(axis[1])
    lateral = np.cross(axis, [0, 0, 1])
    lateral /= np.linalg.norm(lateral)
    C = np.stack([lateral, axis, np.cross(lateral, axis)], 1)
    V = v @ C
    V -= extent(V)[0]
    width, H, _ = np.ptp(V, 0)
    thick = H / (len(events) + 2)
    V[:, 1] *= thick / H
    atlas = dict(np.load(o / "atlas.npz"))
    records = []
    heights = []
    db = dict(np.load(o / "observed.npz"))
    # Same mesh family, split the finite mass of the initial pile among transfers.
    for k in range(len(events) + 1):
        path = np.zeros((n, 3))
        u = V.copy()
        if k == 0:
            u[:, 1] *= 2
            dest = 0
            path[:, 1] = H / 2 - thick
            top = path[0, 1] - thick
        else:
            i, j = events[k - 1]
            tau = np.cumsum(speed[i : j + 1])
            tau = (tau - tau[0]) / max(0.01, tau[-1] - tau[0])
            x = flow[i : j + 1, 2]
            x = x[x > 0]
            dest = direction * np.clip(
                max(
                    speed[i : j + 1].sum(),
                    np.max((x - c[0]) * direction) if len(x) else 0,
                ),
                0.5 * w,
                2 * w,
            )
            end = (
                min(
                    [H / 2]
                    + [y for pos, y in heights if abs(dest - pos) < width * 1.08]
                )
                - thick * 0.5
                - 0.2
            )
            start = -H / 2 + thick * (k - 0.5) - 0.2 * (len(events) - k + 1)
            path[:i, 1] = start
            path[j + 1 :, 1] = end
            path[j + 1 :, 0] = dest
            path[i : j + 1, 0] = dest * tau
            path[i : j + 1, 1] = (
                start * (1 - tau) + end * tau - np.sin(np.pi * tau) * max(0.19 * w, H)
            )
            top = end - thick * 0.5
            atlas[f"color{k}"] = atlas["color0"].copy()
            atlas[f"layer{k}"] = atlas["layer0"].copy()
        heights.append((dest, top))
        B = dict(a)
        B["xyz"] = ((u[None] + path[:, None]) @ C.T + c).astype("f")
        B["R"] = np.tile(a["R"][0], (n, 1, 1))
        B["center"] = B["xyz"].mean(1)
        np.savez(o / f"object{k}.npz", **B)
        records.append(
            dict(
                info,
                group=k,
                transfer=None if k == 0 else list(map(int, events[k - 1])),
            )
        )
    save(o / "scene.json", records)
    np.savez(o / "atlas.npz", **atlas)
    rep = read(o / "atlas.json")
    rep.update(
        hash=digest(o), motion="packet estimates", events=np.asarray(events).tolist()
    )
    save(o / "atlas.json", rep)


if __name__ == "__main__":
    run(next(iter(read("jobs.json"))), sys.argv[1])
