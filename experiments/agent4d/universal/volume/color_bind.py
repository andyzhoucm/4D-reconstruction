from critic import query, save
from common import *
from scene_prompt import brief
from PIL import Image
import shutil
from scipy.optimize import linear_sum_assignment

name = next(iter(read("jobs.json")))
d, t, o, n = inputs(name)
spec = read(o / "input.json")
N = len(spec["targets"])
root = Path("raw", name[:4], "trial").absolute()
entries = read(o / "proposals.json")
choices = read(o / "selection.json")
palette = {
    "blue": [97, 161, 206],
    "pink": [205, 157, 166],
    "red": [190, 69, 50],
    "orange": [203, 106, 53],
    "green": [58, 150, 67],
    "yellow": [225, 190, 58],
    "purple": [134, 79, 154],
    "white": [232] * 3,
    "gray": [116] * 3,
    "black": [39] * 3,
    "brown": [116, 81, 61],
}
img = np.hstack([cv2.resize(frame_rgb(d, i), (320, 240)) for i in [0, n // 2, n - 1]])
prompt = (
    brief(d, spec["targets"], spec)
    + " For each requested object choose the closest color filter tool from "
    + str(list(palette))
    + ' in list order based on the target description and video. Return only {"tool":["ID",...]}'
)
labels = query(
    Path("."),
    "route_only",
    prompt,
    [Image.fromarray(img[:, :, ::-1])],
    lambda a: len(a.get("tool", [])) == N and all(x in palette for x in a["tool"]),
)["tool"]
lab = lambda x: (
    cv2.cvtColor(np.uint8(x).reshape(1, -1, 3), cv2.COLOR_RGB2Lab)[0].astype(float)
    * [0.45, 1, 1]
)
colors = lab([palette[x] for x in labels])
C = np.array([e[0] for e in entries])
S = np.array([e[1] for e in entries])
cost = (
    np.linalg.norm((colors[:, None] - C[None]) * [0.72, 1, 1], axis=2)
    - np.log(np.array([e[2] for e in entries])) * 3
)
for k, j in enumerate(choices):
    if j >= 0:
        cost[k, j] -= 14
ids = linear_sum_assignment(cost)[1]
# Require luminance-invariant chromatic agreement; refine near duplicates by size.
print(name, labels, choices, ids, flush=True)
save(o / "identity.json", dict(filter=labels, prior=choices, selected=ids.tolist()))
assert len(ids) == N and np.max(cost[np.arange(N), ids]) < 38
props = []
for i in range(n):
    im = frame_rgb(d, i)
    F = cv2.cvtColor(cv2.GaussianBlur(im, (7, 7), 1.6), cv2.COLOR_BGR2LAB).astype("f")
    F[:, :, 0] *= 0.45
    pp = []
    for k, j in enumerate(ids):
        w, h = S[j]
        cand = []
        for u in [j] + [
            g
            for g in range(len(C))
            if g != j
            and np.linalg.norm(C[g] - C[j]) < 32
            and np.linalg.norm(C[g, 1:] - C[j, 1:]) < 23
            and abs(np.log(np.prod(S[g]) / w / h)) < 0.94
        ]:
            r = np.array([23, 15, 15])
            if np.linalg.norm(C[u, 1:] - 128) < 14:
                r[1:] = 10
            m = cv2.inRange(F, C[u] - r, C[u] + r)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((6, 6), "uint8"))
            for contour in cv2.findContours(
                m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )[0]:
                x, y, W, H = cv2.boundingRect(contour)
                if W < 0.48 * w or H < 0.49 * h or W > 1.55 * w or H > 1.5 * h:
                    continue
                fill = cv2.contourArea(contour) / W / H
                if fill < 0.5:
                    continue
                err = (
                    np.linalg.norm(np.log([W / w, H / h]))
                    + 1.2 * (1 - fill)
                    + 0.12 * (u != j)
                )
                patch = F[y : y + H : 3, x : x + W : 3].reshape(-1, 3)
                p = np.median(patch, axis=0)
                dc = np.linalg.norm(C[:, 1:] - p[1:], axis=1)
                if dc[j] > 26 or np.dot(p[1:] - 128, C[j, 1:] - 128) < 0:
                    continue
                if (
                    dc[j] > dc[ids].min() + 8
                    and np.linalg.norm(C[ids[np.argmin(dc[ids])], 1:] - C[j, 1:]) > 21
                ):
                    continue
                cand.append(
                    (err + 0.005 * dc[j], np.array([x + W / 2, y + H / 2]), contour)
                )
        pp.append(sorted(cand, key=lambda q: q[0])[:5])
    props.append(pp)
stats = []
(root / "maps").mkdir(exist_ok=True)
prev = [None] * N
for i, pp in enumerate(props):
    M = np.zeros((N, 480, 640), "uint8")
    used = np.zeros((480, 640), "uint8")
    for k in np.argsort(-S[ids].prod(1)):

        def score(q):
            return q[0] + (
                0.0
                if prev[k] is None
                else 0.52 * min(1.3, np.linalg.norm(q[1] - prev[k]) / S[ids[k]].mean())
            )

        for e, xy, c in sorted(pp[k], key=score):
            if e > 1.18:
                continue
            m = cv2.drawContours(np.zeros_like(used), [c], -1, 1, -1)
            if (used & m).sum() > 0.13 * m.sum():
                continue
            M[k] = m & ~used
            used |= m
            prev[k] = xy
            break
    stats.append(dict(objects=M.sum((1, 2)).tolist()))
    np.savez_compressed(root / "maps" / f"{i:04}.npz", retained=M.astype(bool))
coverage = np.sum(np.array([s["objects"] for s in stats]) > 0, axis=0)
print("coverage", coverage, flush=True)
assert min(coverage) >= max(5, 0.06 * n)
save(root / "metrics.json", stats)
save(
    root / "subject.json", dict(groups=[[i] for i in range(N)], subject=spec["targets"])
)
save(
    Path("jobs.json"),
    {name: dict(trial=str(root), count=n, repo=str(Path("code").resolve()))},
)
save(
    o / "motion.json",
    [dict(mode="rigid", tool="rigid", parent=-1, spin=False) for k in range(N)],
)
if (o / "observed.npz").exists():
    (o / "observed.npz").replace(o / "old_obs.npz")
