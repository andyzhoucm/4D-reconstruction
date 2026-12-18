"""Choose visible observations by mask coverage, interior support and temporal diversity."""

import numpy as np, json, cv2
from pathlib import Path

cv2.setNumThreads(1)
read = lambda p: json.loads(p.read_text())
config = read(Path(__import__("os").environ["AGENT4D_CONFIG"]))
tasks = []
extras = []
for name, job in read(Path("jobs.json")).items():
    d = Path(job["trial"])
    out = Path("assets", Path(name).stem).resolve()
    out.mkdir(exist_ok=True)
    groups = read(d / "subject.json")["groups"]
    metrics = read(d / "metrics.json")
    rows = read(d / "tracks.json")
    areas = np.array([r["objects"] for r in metrics])
    tracks = []
    for g, ids in enumerate(groups):
        ids = [int(j) for j in ids if areas[:, int(j)].max() > 0]
        if not ids:
            continue
        size = areas[:, ids].sum(1)
        opts = []
        for span in np.array_split(np.arange(len(size)), min(28, len(size))):
            i = int(span[np.argmax(size[span])])
            if size[i] < max(24, size.max() * 0.30):
                continue
            with np.load(d / "maps" / f"{i:04}.npz") as a:
                m = a["retained"][ids].any(0)
                infer = a.get("inferred", np.zeros_like(m)) & m
            y, x = np.where(m)
            w = np.ptp(x) + 1
            h = np.ptp(y) + 1
            solid = m.sum() / (w * h)
            density = 1 - infer.sum() / m.sum()
            score = m.sum() ** 0.75 * (0.45 + 0.55 * solid) * density**2
            opts.append((score, i, m, infer))
        if not opts:
            raise RuntimeError("no observation " + name)
        opts.sort(key=lambda x: -x[0])
        anchor = opts[0][1]
        selected = [opts[0]]
        other = [
            q
            for q in opts
            if abs(q[1] - anchor) > 0.25 * len(size) and q[0] > 0.52 * opts[0][0]
        ]
        if other:

            def novelty(q):
                i = q[1]
                a = q[2]

                def chip(idx, m):
                    im = cv2.imread(rows[idx]["rgb"])
                    im[~m] = 0
                    x, y, w, h = cv2.boundingRect(m.astype("uint8"))
                    return cv2.resize(im[y : y + h, x : x + w], (40, 40)).astype("f")

                return (
                    np.abs(chip(i, a) - chip(anchor, opts[0][2])).mean()
                    * q[0]
                    / opts[0][0]
                )

            alt = max(other, key=novelty)
            selected.append(alt)
        rec = dict(group=g, ids=ids, anchors=[])
        for q, (score, i, m, infer) in enumerate(selected):
            tag = out / f"obj{g}_a{q}"
            im = cv2.imread(rows[i]["rgb"])
            if infer.any():
                front = cv2.imread(str(d / "render" / f"{i:04}.jpg"))[:480, 640:]
                if front.shape == im.shape:
                    im[infer] = front[infer]
                else:
                    im = cv2.inpaint(im, infer.astype("uint8"), 3, cv2.INPAINT_TELEA)
            assert cv2.imwrite(str(tag) + ".png", im)
            assert cv2.imwrite(str(tag) + "_mask.png", m.astype("uint8") * 255)
            item = dict(
                rgb=str(tag) + ".png",
                mask=str(tag) + "_mask.png",
                seed=42 + q,
                path=str(tag) + ".npz",
                frame=i,
            )
            rec["anchors"].append(item)
            (tasks if q == 0 else extras).append(item)
        tracks.append(rec)
    (out / "tracks.json").write_text(json.dumps(tracks, indent=2))
    print(
        name,
        [(r["ids"], [i["frame"] for i in r["anchors"]]) for r in tracks],
        flush=True,
    )
Path("inference.json").write_text(
    json.dumps(
        dict(
            repo=config["sam_repo"], pipeline=config["pipeline"], items=tasks + extras
        ),
        indent=2,
    )
)
