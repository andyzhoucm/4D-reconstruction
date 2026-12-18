from pose import *
from multiprocessing import Pool


def data(o):
    return [dict(np.load(p)) for p in sorted(o.glob("object*.npz"))]


def masks(o, k, n):
    return observations(np.load(o / "observed.npz"), k)[3]


def proj(obj, i):
    return raster([(a["xyz"][i], a["tri"], a["color"]) for a in obj])
