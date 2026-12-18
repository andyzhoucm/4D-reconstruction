"""Time-consistent candidate splitting and pruning before tool dispatch."""

from common import *
from PIL import Image


def main_piece(m):
    count, L, st, _ = cv2.connectedComponentsWithStats(m.astype("uint8"))
    if count <= 2:
        return m
    j = 1 + np.argmax(st[1:, 4])
    x, y, w, h, a = st[j]
    near = cv2.dilate(
        (L == j).astype("uint8"),
        np.ones((max(3, int(0.08 * h)), max(3, int(0.08 * w))), "uint8"),
    )
    ok = np.zeros(count, bool)
    ok[np.unique(L[near > 0])] = True
    ok |= st[:, 4] > 0.35 * a
    ok[0] = False
    return ok[L]


def binary(im, m, C):
    im = im.astype("f")
    seg = np.sum((im - C.mean(0)) * (C[1] - C[0]), 2) > 0
    return [
        main_piece((cv2.medianBlur(x.astype("uint8"), 3) > 0) & m)
        for x in (m & ~seg, m & seg)
    ]


def split(images, masks):
    samples = [
        im[m][:: max(1, m.sum() // 400)]
        for im, m in zip(images, masks)
        if m.sum() > 140
    ]
    if not samples:
        return
    cv2.setRNGSeed(44)
    _, _, C = cv2.kmeans(
        np.vstack(samples).astype("f"), 2, None, (3, 20, 0.1), 4, cv2.KMEANS_PP_CENTERS
    )
    if np.linalg.norm(C[1] - C[0]) < 49:
        return
    valid = []
    for im, m in zip(images, masks):
        if m.sum() < 180:
            continue
        x, y, w, h = cv2.boundingRect(m.astype("uint8"))
        roi = np.s_[y : y + h, x : x + w]
        a, b = binary(im[roi], m[roi], C)
        frac = min(a.sum(), b.sum()) / m.sum()
        if frac < 0.09:
            continue

        def compact(q):
            u, v, r, s = cv2.boundingRect(q.astype("uint8"))
            return q.sum() / max(1, r * s)

        valid.append(
            min(compact(a), compact(b)) > 0.54 and a.sum() + b.sum() > 0.83 * m.sum()
        )
    if sum(valid) >= max(3, 0.17 * len(masks)):
        return C


def bank(d, rows):
    sample = np.unique(np.linspace(0, len(rows) - 1, 19).astype(int))
    images = [cv2.imread(rows[i]["rgb"]) for i in sample]
    out = d / "proposals"
    out.mkdir(exist_ok=True)
    catalog = []
    for j in rows[0]["masks"]:
        ms = [cv2.imread(rows[i]["masks"][j], 0) > 0 for i in sample]
        obs = [m for m in ms if m.sum() > 90]
        if not obs:
            continue

        def edge(m):
            return bool(
                m[:3].any() or m[-3:].any() or m[:, :3].any() or m[:, -3:].any()
            )

        if np.mean([edge(m) for m in obs]) > 0.62:
            continue
        catalog.append((j, None, 0))
        C = split(images, ms)
        if C is not None:
            catalog.extend([(j, C, k) for k in [0, 1]])
    if not catalog:
        raise ValueError("empty bank")

    def apply(i):
        row = rows[i]
        cache = {}
        files = {}
        for ind, (j, C, k) in enumerate(catalog):
            if C is None:
                files[str(ind)] = row["masks"][j]
                continue
            p = out / f"{i}_{ind}.png"
            if not p.exists():
                if j not in cache:
                    m = cv2.imread(row["masks"][j], 0) > 0
                    cache[j] = binary(cv2.imread(row["rgb"]), m, C)
                assert cv2.imwrite(str(p), cache[j][k].astype("uint8") * 255)
            files[str(ind)] = str(p)
        return dict(rgb=row["rgb"], masks=files)

    return catalog, apply


def gallery(apply, n, num):
    idx = np.unique(np.linspace(0, n - 1, 24, dtype=int))
    rows = [apply(i) for i in idx]
    src = [cv2.imread(r["rgb"]) for r in rows]

    def grid(a):
        return Image.fromarray(np.vstack(a)[:, :, ::-1])

    views = [
        grid(
            [
                np.hstack([cv2.resize(src[i], (240, 180)) for i in ix])
                for ix in np.array_split(np.linspace(0, len(src) - 1, 9, dtype=int), 3)
            ]
        )
    ]
    pages = []
    for j in range(num):
        masks = [cv2.imread(r["masks"][str(j)], 0) for r in rows]
        chips = []
        for part in np.array_split(np.arange(len(rows)), 3):
            i = max(part, key=lambda i: masks[i].sum())
            im = src[i].copy()
            m = masks[i]
            x, y, w, h = cv2.boundingRect(m)
            im[m == 0] //= 9
            size = max(10, round(max(w, h) * 1.22))
            chips.append(
                cv2.resize(
                    cv2.getRectSubPix(im, (size, size), (x + w / 2, y + h / 2)),
                    (162, 162),
                )
            )
        i = np.argmax([m.sum() for m in masks])
        im = src[i].copy()
        cv2.drawContours(
            im,
            cv2.findContours(masks[i], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
            -1,
            (255, 0, 255),
            4,
        )
        lab = np.zeros((162, 92, 3), "uint8")
        cv2.putText(lab, str(j), (9, 93), 0, 1.4, (255, 255, 255), 3)
        pages.append(np.hstack([lab, *chips, cv2.resize(im, (216, 162))]))
        if len(pages) == 6 or j == num - 1:
            views.append(grid(pages))
            pages = []
    return views
