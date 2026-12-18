"""Recover broken tracks with forward/backward flow and a swept support envelope."""

from atlas import *

# The recovery stage reads an immutable first fit in the case directory.
from critic import save
from scipy.ndimage import maximum_filter1d, minimum_filter1d, label
from scipy.optimize import linear_sum_assignment

name = next(iter(read("jobs.json")))
d, t, o, n = inputs(name)
old = Path("first")
A = data(old)
N = len(A)
db = np.load(old / "observed.npz")
obs = [observations(db, k) for k in range(N)]
spec = read(old / "identity.json")
bank = read(old / "proposals.json")
P = np.array([bank[k][0] for k in spec["selected"]])
wh = np.stack([np.median(st[ok, 2:4], 0) for st, ok, *_ in obs])
sz = np.sqrt(wh.prod(1))
starts = np.zeros((N, n, 3))
# Search compact regions at the learned scale. Decrease dependence on
# brightness so a subject can reappear in shadow.
for i in range(n):
    im = frame_rgb(d, i)
    rgb = cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA)
    F = cv2.cvtColor(cv2.GaussianBlur(rgb, (3, 3), 1.0), cv2.COLOR_BGR2LAB).astype("f")
    F[:, :, 0] *= 0.45
    busy = np.zeros((240, 320), "uint8")
    for k in np.argsort(-sz):
        D = (F - np.float32(P[k])) / np.float32([23.0, 12.0, 12.0])
        affinity = np.exp(-0.5 * (D**2).sum(2)) * (1.0 - busy * 0.99)
        s = max(4, round(0.43 * sz[k]))

        def filt(x):
            return cv2.boxFilter(affinity, -1, (x, x))

        middle = filt(s)
        score = middle - 0.81 * filt(2 * s)
        score[:s] = score[-s:] = 0
        score[:, :s] = score[:, -s:] = 0
        st, valid, r, M, _ = obs[k]
        if valid[i]:
            x, y = np.int32(r[i, :2] / 2)
            cv2.circle(score, (x, y), 1, float(score[y, x] + 0.11), -1)
        _, peak, _, (x, y) = cv2.minMaxLoc(score)
        if peak > 0.13 and middle[y, x] > 0.18:
            starts[k, i] = 2 * x, 2 * y, peak
            cv2.rectangle(
                busy, (x - s // 2, y - s // 2), (x + s // 2, y + s // 2), 1, -1
            )
# Bidirectional prediction through weak detections. Require a nearby
# temporal neighbor before treating an isolated patch as an observation.
tracks = []
for k in range(N):
    D = starts[k]
    q = D[:, :2]
    ok = D[:, 2] > 0
    bad = np.linalg.norm(q - median_filter(q, (3, 1)), axis=1) > 0.6 * sz[k]
    ok &= ~bad
    if ok.sum() < 4:
        q = obs[k][2][:, :2]
        ok = obs[k][1]

    def follow(step):
        out = np.zeros((n, 3))
        ix = range(n) if step > 0 else range(n - 1, -1, -1)
        pos = None
        weight = 0
        for i in ix:
            if pos is not None:
                flow = np.load(d / "flow" / f"{min(i, i - step):04}.npy", mmap_mode="r")
                x, y = np.int32(pos)
                rad = int(0.28 * sz[k])
                patch = flow[
                    int(step < 0),
                    max(y - rad, 0) : y + rad : 2,
                    max(x - rad, 0) : x + rad : 2,
                ].astype(float)
                if patch.size:
                    v = np.median(patch, axis=(0, 1))
                    if np.linalg.norm(v) < sz[k] * 1.3:
                        pos += v
                weight *= 0.92
            if ok[i]:
                if (
                    pos is None
                    or weight < 0.2
                    or np.linalg.norm(pos - q[i]) > sz[k] * 0.8
                ):
                    pos = q[i].copy()
                else:
                    pos = 0.32 * pos + 0.68 * q[i]
                weight = 1.0
            if pos is not None:
                out[i] = *pos, weight
        return out

    a, b = follow(1), follow(-1)
    p = (a[:, :2] * a[:, 2:] + b[:, :2] * b[:, 2:]) / np.maximum(
        a[:, 2:] + b[:, 2:], 1e-10
    )
    p = median_filter(p, (3, 1))
    u = maximum_filter1d(p, 7, axis=0) - minimum_filter1d(p, 7, axis=0)
    ids, c = label(np.linalg.norm(u, axis=1) < 0.25 * sz[k])
    for j in range(1, c + 1):
        z = ids == j
        if z.sum() >= 4:
            p[z] = np.median(p[z], axis=0)
    tracks.append(smooth(p, 0.85))
P = np.stack(tracks)
np.savez(o / "recovery.npz", source=starts, filtered=P)
# Retain the selected SAM meshes. Work in the support coordinate system.
meta = read(old / "support.json")
C = np.array(meta["camera"])
local = []
half = []
for k, a in enumerate(A):
    v = a["xyz"][0] @ C
    v -= extent(v)[0]
    u = np.ptp(v, 0)
    scale = np.median(wh[k] / u[:2])
    v *= np.clip(scale, 0.9, 1.12)
    local.append(v)
    half.append(np.ptp(v, 0) / 2)
h = np.array(half)
floor = np.percentile((P[:, :, 1] + h[:, 1, None]), 94)
Z = np.zeros((N, n))
for k in np.argsort(-h[:, 1]):
    y = P[k, :, 1]
    foot = y + h[k, 1]
    near = np.abs(foot - floor) < 0.44 * h[k, 1]
    y[near] = floor - h[k, 1]
# Only posit a contact on observed support with sufficiently small residual.
for _ in range(N):
    for k in range(N):
        for j in range(N):
            if j == k:
                continue
            diff = P[k] - P[j]
            height = h[k, 1] + h[j, 1]
            lock = (np.abs(diff[:, 0]) < h[j, 0] + 0.32 * h[k, 0]) & (
                np.abs(diff[:, 1] + height) < 0.21 * height
            )
            still = (
                maximum_filter1d(np.linalg.norm(np.gradient(P[k], axis=0), axis=1), 3)
                < 0.12 * sz[k]
            )
            mask = lock & still
            P[k, mask, 1] = P[j, mask, 1] - height - 0.35
# Project the pairwise swept boxes to depth constraints. Choose a single
# ordering per overlap interval, so a hidden body never teleports in front.
for k in range(N):
    for j in range(k):
        delta = P[k] - P[j]
        width = h[k] + h[j]
        minimum = np.minimum(delta[:-1], delta[1:])
        maximum = np.maximum(delta[:-1], delta[1:])
        busy = ((minimum < width[:2] + 0.09) & (maximum > -width[:2] - 0.09)).all(1)
        active = np.r_[busy, False] | np.r_[False, busy]
        demand = np.where(active, Z[j] + width[2] + 0.8, 0)
        profile = maximum_filter1d(demand, 7)
        Z[k] = np.maximum(Z[k], np.maximum(demand, smooth(profile, 1.25)))
for k, a in enumerate(A):
    world = local[k][None] + np.c_[P[k, :, 0], P[k, :, 1] - floor, Z[k]][:, None]
    a["xyz"] = np.float32(world @ C.T + [0, floor, 0])
    a["center"] = a["xyz"].mean(1)
    np.savez(o / f"object{k}.npz", **a)
meta.update(origin=float(floor), solver="bidirectional_swept")
save(o / "support.json", meta)
save(o / "scene.json", read(old / "scene.json"))
info = read(old / "atlas.json")
info.update(hash=digest(o), refit="bidirectional_swept")
save(o / "atlas.json", info)
print("depth range", np.ptp(Z, 1), flush=True)
