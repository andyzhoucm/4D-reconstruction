from atlas import *
from critic import save


def print_face(name):
    d, t, o, n = inputs(name)
    A = data(o)
    k = read(o / "aperture.json")["host"]
    a = A[k]
    f = a["tri"]
    st, ok, r, M, S = observations(np.load(o / "observed.npz"), k)
    db = dict(np.load(o / "atlas.npz"))
    best = -1
    for i in np.flatnonzero(ok)[::3]:
        b = frame_rgb(d, i)
        m = cv2.erode((M[i] == 255).astype("uint8"), np.ones((5, 5), "uint8"))
        score = m.sum() * np.log1p(
            cv2.Laplacian(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), cv2.CV_32F)[m > 0].var()
        )
        if score > best:
            best = score
            ref = i
            im = b
            mask = M[i] == 255
    v = a["xyz"][ref]
    p = v[f].mean(1)
    z = raster([(v, f, a["color"])])[2]
    x, y = np.rint(p[:, :2]).astype(int).T
    valid = (
        mask[y, x]
        & (abs(p[:, 2] - z[y, x]) < 3)
        & (abs(unit_normals(v, f)[:, 2]) > 0.14)
    )
    # Pull only from object pixels at the silhouette.
    from scipy.ndimage import distance_transform_edt

    iy, ix = distance_transform_edt(~mask, return_indices=True, return_distances=False)
    b = im[iy, ix]
    b = cv2.addWeighted(b, 1.46, cv2.GaussianBlur(b, (0, 0), 1.05), -0.46, 0)
    zoom = min(4.0, 440 / np.ptp(v[:, 1]), 600 / np.ptp(v[:, 0]))
    off = np.array([320, 240]) - extent(v)[0][:2] * zoom
    tex = cv2.warpAffine(
        b, np.c_[np.eye(2) * zoom, off], (640, 480), flags=cv2.INTER_CUBIC
    )
    # Exterior print must never appear on the cavity side of the shell.
    nx = unit_normals(v, f)
    sg = np.sign(np.sum((p - v.mean(0)) * nx))
    high = v.copy()
    high[:, :2] = (v[:, :2] - v[:, :2].min(0) + 2) * 6
    size = tuple(map(int, np.ceil(high[:, :2].max(0) + 16).astype(int)))
    depth = raster([(high, f, a["color"])], size)[2]
    xx, yy = np.rint(high[f][:, :, :2].mean(1)).astype(int).T
    valid &= abs(depth[yy, xx] - p[:, 2]) < 0.6
    layer = db[f"layer{k}"]
    neutral = np.percentile(im[mask], 71, axis=0)
    db[f"color{k}"][:] = neutral
    layer[:, 3::3] = 0
    layer[valid, 0] = len(db["frames"])
    uv = layer[:, 1:].reshape(-1, 3, 3)
    uv[valid, :, :2] = v[f[valid], :2] * zoom + off
    uv[valid, :, 2] = 1
    db["frames"] = np.concatenate((db["frames"], tex[None]))
    db["ids"] = np.append(db["ids"], ref)
    np.savez(o / "atlas.npz", **db)
    report = read(o / "atlas.json")
    report.update(sharp_frame=int(ref), sharp_faces=int(valid.sum()))
    save(o / "atlas.json", report)
    print(ref, valid.sum())


if __name__ == "__main__":
    print_face(next(iter(read("jobs.json"))))
