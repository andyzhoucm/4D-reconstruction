from pose import observations
from common import *
from multiprocessing import Pool


def run(name):
    d, tracks, out, n = inputs(name)
    with np.load(out / "observed.npz") as db:
        info = [observations(db, j) for j in range(len(tracks))]
    total = np.zeros((len(info), n, 4))
    for i in range(n - 1):
        flow = np.load(d / "flow" / f"{i:04}.npy", mmap_mode="r")
        for j, (st, valid, r, m, sup) in enumerate(info):
            if not (valid[i] and valid[i + 1]):
                continue
            y, x = np.where(m[i] == 255)
            step = max(1, len(x) // 600)
            y, x = y[::step], x[::step]
            if len(x) < 8:
                continue
            value = flow[0, y, x].astype("f")
            a, b = np.rint(np.stack([x, y], 1) + value).astype(int).T
            a = a.clip(0, 639)
            b = b.clip(0, 479)
            ok = (m[i + 1][b, a] > 0) & (
                np.linalg.norm(value + flow[1, b, a], axis=1) < 1.8
            )
            if ok.sum() < 6:
                continue
            dx, dy = np.median(value[ok], 0)
            total[j, i + 1] = (
                dx,
                dy,
                np.median(abs(value[ok, 0] - dx)),
                np.median(abs(value[ok, 1] - dy)),
            )
    np.save(out / "motion_flow.npy", total)
    for j, (st, valid, r, m, sup) in enumerate(info):
        w = median_filter(r[:, 2], 7)
        u = total[j, :, 0] - np.diff(r[:, 0], prepend=r[0, 0])
        u[~valid] = 0
        x = (
            np.cumsum(-smooth(u, 2) * 2 / np.maximum(w, np.percentile(w, 80) * 0.65))
            * 57.3
        )
        print(
            name[:4],
            j,
            np.round(x[np.linspace(0, n - 1, 12).astype(int)]).astype(int).tolist(),
            flush=True,
        )


with Pool(5) as pool:
    pool.map(run, read("jobs.json"))
