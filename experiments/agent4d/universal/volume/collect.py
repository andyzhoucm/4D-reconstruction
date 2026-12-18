from common import *
from multiprocessing import Pool


def frame(i):
    with np.load(d / "maps" / f"{i:04}.npz") as a:
        m = a["retained"]
        inferred = a.get("inferred", np.zeros_like(m[0]))
    dep = np.load(d / "depth" / f"{i:06}.npy")
    result = []
    for t in tracks:
        u = selected_mask(m[t["ids"]].any(0))
        y, x = np.where(u)
        if len(x):
            b = cv2.boundingRect(u.astype("uint8"))
            y0, x0 = b[1], b[0]
            crop = np.s_[y0 : y0 + b[3], x0 : x0 + b[2]]
            data = u[crop].astype("uint8") * 255
            data[inferred[crop] & u[crop]] = 128
            depth = float(np.median(dep[u]) / np.median(dep[::8, ::8]))
            result.append((b, len(x), depth, cv2.imencode(".png", data)[1]))
        else:
            result.append(((0, 0, 0, 0), 0, 0.0, np.array([], dtype="uint8")))
    return result


if __name__ == "__main__":
    for name in read("jobs.json"):
        d, tracks, out, n = inputs(name)
        if (out / "observed.npz").exists():
            continue
        with Pool(6) as pool:
            rows = pool.map(frame, range(n))
        arrays = {}
        for j, seq in enumerate(zip(*rows)):
            arrays[f"stats{j}"] = np.array([[*b, a, z] for b, a, z, v in seq], float)
            for i, r in enumerate(seq):
                arrays[f"m{j}_{i}"] = r[-1]
        np.savez(out / "observed.tmp.npz", **arrays)
        (out / "observed.tmp.npz").replace(out / "observed.npz")
        print(name, n, flush=True)
