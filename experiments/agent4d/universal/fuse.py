"""Match alternate observations over the entire sequence, never by path."""

import numpy as np, cv2, json, sys
from pathlib import Path
from scipy.optimize import linear_sum_assignment

d = Path(sys.argv[1])
job = json.loads((d / "seed.json").read_text())
rows = job["frames"]
groups = job["groups"]
n = len(rows)


def load(g, i):
    return np.load(d / f"group{g}_{i}.npy", mmap_mode="r")


links = [[(0, j)] for j in range(len(groups[0]["boxes"]))]
if len(groups) == 2:
    a, b = [len(g["boxes"]) for g in groups]
    hits = np.zeros((a, b))
    union = hits.copy()
    for i in range(n):
        x, y = [
            (load(g, i)[:, ::4, ::4] > 0).reshape(c, -1).astype("f")
            for g, c in enumerate([a, b])
        ]
        h = x @ y.T
        hits += h
        union += x.sum(1)[:, None] + y.sum(1) - h
    iou = hits / np.maximum(1, union)
    used = set()
    for u, v in zip(*linear_sum_assignment(-iou)):
        if iou[u, v] > 0.43:
            links[u].append((1, int(v)))
            used.add(v)
    links.extend([[(1, j)] for j in range(b) if j not in used])
sizes = []
centers = []
for i, row in enumerate(rows):
    logits = [load(g, i).astype("f") for g in range(len(groups))]
    scores = []
    for pair in links:
        values = [logits[g][j] for g, j in pair]
        weights = [1 / (0.25 + abs(i - groups[g]["seed"]) / n) for g, j in pair]
        scores.append(
            0.6 * np.average(values, axis=0, weights=weights)
            + 0.4 * np.maximum.reduce(values)
        )
    scores = np.asarray(scores, "f")
    order = np.argmax(scores, axis=0)
    row["masks"] = {}
    depth = np.load(d / "depth" / f"{i:06}.npy")
    center = []
    for j, s in enumerate(scores):
        m = (s > 0) & (order == j)
        path = d / f"{i}_{j + 1}.png"
        assert cv2.imwrite(str(path), m.astype("uint8") * 255)
        row["masks"][str(j)] = str(path)
        center.append(
            float(np.median(depth[m]) / np.median(depth)) if m.any() else None
        )
    centers.append(center)
    sizes.append([(x > 0).sum().item() for x in scores])
(d / "tracks.json").write_text(json.dumps(rows))
(d / "fusion.json").write_text(
    json.dumps(dict(links=links, sizes=sizes, centers=centers))
)
