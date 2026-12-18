"""Mask discovery using temporal evidence only, independent of path and class."""

import torch, sys, numpy as np, json, os
from pathlib import Path
from PIL import Image, ImageFilter
from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

d = Path(sys.argv[1]).resolve()
rows = json.load(open(d / "tracks.json"))
n = len(rows)
cfg = {
    "config": "configs/sam2.1/sam2.1_hiera_l.yaml",
    "checkpoint": os.environ["SAM2_CHECKPOINT"],
}
net = build_sam2(
    cfg["config"], cfg["checkpoint"], device="cuda", apply_postprocessing=False
)
amg = SAM2AutomaticMaskGenerator(
    net,
    points_per_side=48,
    points_per_batch=32,
    pred_iou_thresh=0.73,
    stability_score_thresh=0.86,
)


def flow(i):
    z = np.load(d / "flow" / f"{i:04}.npy", mmap_mode="r")[0].astype("f")
    residual = z - np.median(z[::8, ::8], axis=(0, 1))
    return np.linalg.norm(residual, axis=-1)


energy = []
fields = []
for i in range(n - 1):
    mag = flow(i)
    fields.append(np.minimum(mag / 4, 1).astype("f"))
    energy.append(float(np.mean(np.minimum(mag, 12))))
activity = np.mean(fields, axis=0)
seeds = []
for window in np.array_split(np.arange(n - 1), min(5, n - 1)):
    target = np.percentile(np.array(energy)[window], 65)
    seeds.append(int(window[np.argmin(abs(np.array(energy)[window] - target))]))


def proposals(t):
    img = np.asarray(Image.open(rows[t]["rgb"]).convert("RGB"))
    local = np.mean(fields[max(t - 2, 0) : t + 3], axis=0)
    saliency = 0.4 * activity + 0.6 * local
    options = []
    for candidate in amg.generate(img):
        m = candidate["segmentation"]
        area = m.mean()
        if not 0.00065 <= area < 0.26:
            continue
        y, x = np.where(m)
        height, width = m.shape
        touches = sum(
            [
                int(x.min() <= 2),
                int(y.min() <= 2),
                int(x.max() >= width - 3),
                int(y.max() >= height - 3),
            ]
        )
        density = float(saliency[m].mean())
        support = float(np.mean(saliency[m] > 0.2))
        score = (
            (density + 0.08)
            * area**0.39
            * candidate["stability_score"]
            * (0.5 + 0.5 * support)
            * (0.25**touches)
        )
        options.append((score, touches, m))
    if not options:
        return []
    # An interacting assembly may have stationary or briefly exposed parts.
    # Prefer masks near the anchor and allow nested parts by subtracting overlaps.
    best, _, anchor = max(options, key=lambda x: x[0])
    radius = max(2, int(0.08 * np.sqrt(anchor.sum())))
    adjacent = (
        np.asarray(
            Image.fromarray(anchor.astype("uint8")).filter(
                ImageFilter.MaxFilter(2 * radius + 1)
            )
        )
        > 0
    )
    chosen = [(best, anchor)]
    claimed = anchor.copy()
    pool = []
    for score, touches, m in options:
        fresh = m & ~claimed
        if (touches and score < 0.22 * best) or fresh.sum() < 0.15 * m.sum():
            continue
        contact = ((adjacent & fresh).sum() / fresh.sum()) ** 0.5
        affinity = score + best * contact
        if (not touches and m.mean() < 0.145) or affinity >= 0.15 * best:
            pool.append((affinity, m))
    for score, m in sorted(pool, key=lambda x: -x[0]):
        fresh = m & ~claimed
        if fresh.sum() < 0.15 * m.sum() or (claimed | m).mean() > 0.58:
            continue
        chosen.append((score, fresh))
        claimed |= fresh
        if len(chosen) == 10:
            break
    return chosen


with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    candidates = {i: proposals(i) for i in seeds}
quality = {i: sum(a for a, m in masks) for i, masks in candidates.items()}
seed = max(quality, key=quality.get)
if not candidates[seed]:
    raise ValueError("no stable masks")


# Choose a complementary view by maximizing unobserved motion and mask support.
def union(i):
    return np.logical_or.reduce([m for _, m in candidates[i]])


selected = [seed]
remaining = [i for i in seeds if i != seed and candidates[i]]
if remaining:
    anchor = union(seed)

    def novelty(i):
        m = union(i)
        return (
            np.logical_xor(m, anchor).sum() / max(1, (m | anchor).sum())
            + 0.25 * abs(i - seed) / n
        ) * quality[i] ** 0.5

    selected.append(max(remaining, key=novelty))
groups = []
for g, t in enumerate(selected):
    paths = []
    for j, (score, m) in enumerate(candidates[t]):
        p = d / f"seed_{g}_{j}.png"
        Image.fromarray(m.astype("uint8") * 255).save(p)
        paths.append(str(p))
    groups.append(dict(seed=t, boxes=paths))
(d / "seed.json").write_text(
    json.dumps(dict(cfg, groups=groups, out=str(d), frames=rows))
)
(d / "focus.json").write_text(json.dumps(dict(frame=seed, motion="SURFACE")))
(d / "decisions.jsonl").write_text(
    json.dumps(
        dict(
            qwen_called=False,
            policy="multi-anchor SAM2 and RAFT",
            qualities=quality,
            seeds=selected,
        )
    )
    + "\n"
)
