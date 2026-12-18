import numpy as np, cv2, ctypes as ct, os, json, sys
from pathlib import Path
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d, median_filter

cv2.setNumThreads(1)
read = lambda p: json.loads(Path(p).read_text())
fn = ct.CDLL(str(Path("work/r.so").resolve())).render
fn.restype = None


def raster(objects, size=(640, 480), bg=(81, 73, 65)):
    w, h = size
    im = np.full((h, w, 3), bg, "uint8")
    ids = np.zeros((h, w), "uint8")
    z = np.full((h, w), np.inf, "f")
    for j, (v, f, c) in enumerate(objects):
        u = np.ascontiguousarray(np.column_stack((v, c)), dtype="f")
        t = np.ascontiguousarray(f, dtype="i")
        fn(
            w,
            h,
            len(t),
            *[ct.c_void_p(x.ctypes.data) for x in (u, t, z, im, ids)],
            j + 1,
        )
    return im, ids, z


def extent(v):
    lo, hi = v.min(0), v.max(0)
    return (lo + hi) / 2, hi - lo


def unit(x):
    return x / np.maximum(1e-9, np.linalg.norm(x, axis=-1, keepdims=True))


def smooth(a, s=1):
    return gaussian_filter1d(a.astype(float), s, axis=0, mode="nearest")


def interpolate(a, ok):
    ix = np.flatnonzero(ok)
    if not len(ix):
        raise ValueError("empty track")
    for v in a.reshape(len(a), -1).T:
        v[:] = np.interp(np.arange(len(a)), ix, v[ix])
    return a


def rot(rv):
    return Rotation.from_rotvec(rv).as_matrix()


def rvec(r):
    return Rotation.from_matrix(r).as_rotvec()


def ortho(r):
    u, s, v = np.linalg.svd(r)
    u[..., :, -1] *= np.sign(np.linalg.det(u @ v))[..., None]
    return u @ v


def material(p):
    with np.load(p) as a:
        return [a[k] for k in ["v", "f", "color", "n"]]


def frame_rgb(d, i):
    return cv2.imread(str(d / "frames" / f"{i:06}.png"))


def inputs(name):
    j = read("jobs.json")[name]
    d = Path(j["trial"])
    root = Path("assets", Path(name).stem)
    tracks = read(root / "tracks.json")
    out = Path("work", root.name)
    out.mkdir(exist_ok=True)
    return d, tracks, out, j["count"]


def selected_mask(m):
    if not m.any():
        return m
    n, l, stats, centers = cv2.connectedComponentsWithStats(m.astype("uint8"))
    a = stats[:, 4]
    big = np.argmax(a[1:]) + 1
    # Remove only isolated outliers with weak support.
    near = np.linalg.norm(centers - centers[big], axis=1) < 1.3 * max(stats[big, 2:4])
    ok = (a > 0.20 * a[big]) | (near & (a > 0.01 * a[big]))
    ok[0] = False
    return ok[l]
