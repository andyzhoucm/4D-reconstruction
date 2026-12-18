"""Bake temporally persistent per-triangle image projections with visibility tests."""

from measure import *
from scipy.sparse import csr_matrix, diags
import hashlib, traceback


def digest(o):
    return [
        hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(o.glob("object*.npz"))
    ]


def unit_normals(v, f):
    a, b, c = v[f].transpose(1, 0, 2)
    return unit(np.cross(b - a, c - a))


def accumulation(f, n):
    m = len(f)
    incidence = csr_matrix(
        (np.ones(f.size, dtype="f"), (f.ravel(), np.repeat(np.arange(m), 3))),
        shape=(n, m),
    )
    return diags(1.0 / np.maximum(incidence.sum(1).A1, 1)) @ incidence


VERSION = 8
from coverage_filter import surface_completion, reject_glare


def native_patch(root, meta, guide, valid):
    # One native-resolution window per donor. Map pixel centres, including
    # letterboxing, back to the original frame before any filtering.
    path = root / meta["source"]
    if meta["scale"] >= 0.99 or not path.is_file() or not valid.any():
        return None
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        return None
    src = cv2.imread(str(path))
    ypad, xpad = meta["pad"]
    x, y, w, h = cv2.boundingRect(valid)
    zoom = min(1 / meta["scale"], 623 / (w + 4), 463 / (h + 4))
    if zoom < 1.1:
        return None
    shift = np.array([319.5, 239.5]) - zoom * np.array(
        [x + (w - 1) * 0.5, y + (h - 1) * 0.5]
    )
    H = np.column_stack([np.eye(2) * zoom, shift])
    M = H.copy()
    M[:, :2] *= meta["scale"]
    M[:, 2] += zoom * (np.array([xpad, ypad]) + 0.5 * meta["scale"] - 0.5)
    warp = lambda im, T: cv2.warpAffine(im, T, (640, 480), flags=cv2.INTER_CUBIC)
    raw = warp(src, M)
    weight = cv2.warpAffine((valid > 0).astype("f"), H, (640, 480))
    safe = cv2.distanceTransform((weight > 0.85).astype("uint8"), cv2.DIST_L2, 5)
    base = warp(guide, H).astype("f")
    sharp = cv2.addWeighted(
        raw, 1.43, cv2.GaussianBlur(raw, (0, 0), 1.1), -0.43, 0
    ).astype("f")
    trust = np.clip(safe / (1.5 * zoom), 0, 1) * np.clip(
        (raw.max(2).astype("f") + 8) / (base.max(2) + 8) * 3 - 1.36, 0, 1
    )
    return (
        np.uint8(np.clip(base + trust[:, :, None] * (sharp - base), 0, 255)),
        zoom,
        shift,
    )


def repair_prior(prior, c, w, agg, f):
    # Repeated front-side observations can overturn a hallucinated prior.
    # Use a robust inlier test, including for dark inner surfaces.
    mass = w.sum(1)
    mu = (w[:, :, None] * c).sum(1) / np.maximum(mass[:, None], 1.0e-5)
    for _ in range(3):
        err = np.linalg.norm(c - mu[:, None], axis=2)
        rw = w / (1 + (err / 42) ** 2)
        mu = (rw[:, :, None] * c).sum(1) / np.maximum(rw.sum(1, keepdims=True), 1.0e-5)
    consensus = (w * (err < 53)).sum(1) / np.maximum(mass, 0.001)
    reliable = (w > 0.055).sum(1)
    gain = (
        np.clip(mass / 0.72, 0, 1)
        * np.clip((consensus - 0.28) / 0.42, 0, 1)
        * np.clip((reliable - 1) / 2, 0, 1)
    )
    # Avoid carrying an erroneous patch into gaps between supported vertices.
    support = gain.copy()
    for _ in range(4):
        q = agg @ support[f].mean(1)
        b = (agg @ (mu * support[:, None])[f].mean(1)) / np.maximum(q[:, None], 1.0e-5)
        add = 0.72 * q * (1 - support)
        mu = (mu * support[:, None] + b * add[:, None]) / np.maximum(
            (support + add)[:, None], 1.0e-5
        )
        support += add
    return prior + (mu - prior) * np.clip(support[:, None] * 1.12, 0, 1)


def diffuse(prior, c, confidence, agg, f):
    # Fit a persistent material. A dark observation of a bright surface can be
    # a cast shadow. Repeating a shadow in many frames does not make it paint.
    peak = c.max(2)
    ref = prior.max(1)[:, None]
    ratio = (peak + 12) / (ref + 12)
    chroma = (c + 12) / (peak[:, :, None] + 12)
    base = (prior[:, None] + 12) / (ref[:, :, None] + 12)
    delta = np.linalg.norm(chroma - base, axis=2)
    trust = np.clip((ratio - 0.52) / 0.35, 0, 1) / (1 + (delta / 0.48) ** 4)
    trust *= 1 / (1 + (np.maximum(0, ratio - 1.35) / 0.6) ** 2)
    w = confidence * trust
    col = prior.copy()
    for it in range(3):
        robust = w / (1 + (np.linalg.norm(c - col[:, None], axis=2) / 57) ** 2)
        col = ((robust[:, :, None] * c).sum(1) + prior * 0.65) / (
            0.65 + robust.sum(1, keepdims=True)
        )
    # Bound the influence of the video on the low-frequency material.
    mixing = 0.71 / (1 + (np.linalg.norm(col - prior, axis=1) / 105) ** 2)
    out = prior + mixing[:, None] * (col - prior)
    for _ in range(2):
        avg = agg @ out[f].mean(1)
        out += (avg - out) * (
            0.48 / (1 + (np.linalg.norm(avg - out, axis=1) / 25) ** 2)
        )[:, None]
    return out.astype("f")


def detail(source, guide, valid):
    # Decompose each observation relative to the rendered diffuse material.
    # Estimate the local illumination field within each visible instance.
    out = guide.copy()
    for k in np.unique(valid):
        if k == 0:
            continue
        x, y, w, h = cv2.boundingRect((valid == k).astype("uint8"))
        sl = np.s_[y : y + h, x : x + w]
        m = (valid[sl] == k).astype("f")
        raw = source[sl].astype("f")
        ref = guide[sl].astype("f")
        sigma = np.clip(np.sqrt(m.sum()) * 0.054, 2.2, 15)
        blur = lambda a: cv2.GaussianBlur(
            a, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT
        )
        avg = lambda a: blur(a * m[:, :, None]) / np.maximum(blur(m)[:, :, None], 0.001)
        low = avg(raw)
        high = raw - low
        # Keep printed details with strong local contrast. Do not bake large
        # exposure changes, occlusion edges or contact shadows into the model.
        pk = raw.max(2)
        base = ref.max(2)
        shade = np.clip(((pk + 10) / (base + 10) - 0.48) / 0.37, 0, 1)
        chroma = np.linalg.norm(
            (raw + 12) / (pk[:, :, None] + 12) - (ref + 12) / (base[:, :, None] + 12),
            axis=2,
        )
        contrast = np.linalg.norm(high, axis=2)
        evidence = np.clip((contrast - 15) / 65, 0, 1)
        bright = np.clip((raw.min(2) - low.min(2) - 38) / 66, 0, 1)
        consistency = 1 / (1 + (chroma / 0.66) ** 4)
        amount = shade * np.maximum(consistency, bright)
        weight = np.clip(
            cv2.distanceTransform(m.astype("uint8"), cv2.DIST_L2, 5) / 3, 0, 1
        )
        # Subtract the local bias for mild detail. Preserve high-contrast ink.
        correction = raw - ref
        micro = np.clip(correction - avg(correction), -24, 24)
        strength = np.maximum(evidence, bright)
        # Where a coherent print is visible, replace the blurry duplicate
        # in the geometry prior, including the space between strokes.
        r = int(np.clip(round(1.15 * sigma), 1, 18))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        printed = cv2.morphologyEx((bright * m).astype("f"), cv2.MORPH_CLOSE, kernel)
        halo = cv2.GaussianBlur(cv2.dilate(printed, kernel), (0, 0), r * 0.42)
        # Require a locally pale feature in BOTH the projected prior and image.
        guide_bright = np.clip((ref.min(2) - avg(ref).min(2) - 10) / 40, 0, 1)
        match = cv2.dilate(guide_bright.astype("f"), kernel)
        halo *= cv2.dilate(match, kernel)
        strength = np.maximum(strength, halo)
        amount = np.maximum(amount, shade * halo)
        change = (1 - strength[:, :, None]) * 0.45 * micro + strength[
            :, :, None
        ] * correction
        # Preserve fine dark strokes on light surfaces without restoring
        # positive glints filtered above. Never extend outside known masks.
        stroke = np.clip((low.mean(2) - raw.mean(2) - 5) / 24, 0, 1)
        stroke *= np.clip((ref.min(2) - 86) / 50, 0, 1)
        change += stroke[:, :, None] * (0.88 * correction - change)
        color = ref + (weight * amount)[:, :, None] * change
        out[sl][m > 0] = np.clip(color[m > 0] + 0.5, 0, 255).astype("uint8")
    return out


import fcntl, functools


def exclusive(step):
    @functools.wraps(step)
    def locked(name):
        folder = Path("work") / Path(name).stem
        folder.mkdir(exist_ok=True)
        with (folder / ".render.lock").open("a") as fd:
            fcntl.flock(fd, fcntl.LOCK_EX)
            if (Path("videos") / name).is_file():
                return
            return step(name)

    return locked


@exclusive
def sample(name):
    d, t, o, n = inputs(name)
    h = digest(o)
    if (
        (o / "atlas.json").exists()
        and read(o / "atlas.json").get("material") == VERSION
        and read(o / "atlas.json")["hash"] == h
    ):
        return
    A = data(o)
    info = read(o / "scene.json")
    db = np.load(o / "observed.npz")
    ix = np.unique(
        np.r_[
            np.linspace(0, n - 1, min(n, 48)).round().astype(int),
            [k["anchor"] for k in info],
            [np.argmax(db[f"stats{j}"][:, 4]) for j in range(len(t))],
        ]
    )
    repairs = []
    valids = []
    orient = []
    ims = []
    colors = []
    support = []
    records = [[] for x in A]
    faces = []
    for a, obj in zip(A, info):
        v = a["xyz"][obj["anchor"]]
        x, y, z = (v - v.mean(0))[a["tri"]].transpose(1, 0, 2)
        orient.append(1 if np.sum(x * np.cross(y, z)) >= 0 else -1)
    for i in ix:
        source = frame_rgb(d, i)
        im, id, dep = proj(A, i)
        ims.append(source)
        valids.append(np.zeros_like(id))
        for j, a in enumerate(A):
            st = db[f"stats{j}"][i]
            mask = np.zeros_like(id)
            if st[4] > 0:
                x, y, w, hh = st[:4].astype(int)
                mask[y : y + hh, x : x + w] = cv2.imdecode(db[f"m{j}_{i}"], 0)
            seen = (mask == 255) & (id == j + 1)
            valids[-1][seen] = j + 1
            iou = seen.sum() / max(1, ((mask == 255) | (id == j + 1)).sum())
            dist = cv2.distanceTransform(seen.astype("uint8"), cv2.DIST_L2, 5)
            v = a["xyz"][i]
            f = a["tri"]
            N = unit_normals(v, f)

            def reliability(p):
                x, y = np.rint(p[:, :2]).astype(int).T
                valid = (x >= 0) & (x < 640) & (y >= 0) & (y < 480)
                x = x.clip(0, 639)
                y = y.clip(0, 479)
                gap = abs(dep[y, x] - p[:, 2])
                dz = max(1.25, np.ptp(v, 0).max() * 0.009)
                gate = np.clip(1.45 - gap / dz, 0, 1)
                return (np.minimum(1, dist[y, x] / 2.25) * gate * valid).astype(
                    "f"
                ), source[y, x].astype("f")

            good, c = reliability(v)
            center, cc = reliability(v[f].mean(1))
            facing = np.maximum(0, -orient[j] * N[:, 2])
            qual = 0.15 + 0.85 * iou**2
            score = (facing**1.25) * qual * (0.6 * center + 0.4 * good[f].mean(1))
            # Prefer a view free of specular streaks for a coherent region.
            gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
            med = cv2.medianBlur(gray, 5)
            peak = cv2.dilate(
                np.maximum(0, gray.astype("f") - med), np.ones((3, 3), "uint8")
            )
            xx, yy = np.rint(v[f][:, :, :2].mean(1)).astype(int).T
            hot = np.clip((peak[yy.clip(0, 479), xx.clip(0, 639)] - 16) / 45, 0, 1)
            score *= 1 - 0.62 * hot
            records[j].append((score.astype("f"), good, c, center))
    for j, a in enumerate(A):
        f = a["tri"]
        X = a["xyz"]
        v = X[info[j]["anchor"]]
        nv = len(v)
        score, w, c, center = [np.stack(row, axis=1) for row in zip(*records[j])]
        agg = accumulation(f, nv)
        # Preserve large coherent image regions on connected patches. Prefer one donor
        # per patch to avoid washing out text, edges and printed patterns.
        N = unit_normals(v, f)
        area = np.linalg.norm(
            np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1
        )
        chart = np.argmax(abs(N), axis=1) * 2 + (
            N[np.arange(len(N)), abs(N).argmax(1)] > 0
        )
        if "articulation" in a:
            chart += (a["articulation"].reshape(-1)[f].mean(1) > 0.5) * 6
        if "joint_split" in a:
            chart += (f[:, 0] >= int(a["joint_split"])) * 6
        if "piece_ranges" in a:
            chart += (f[:, 0] >= a["piece_ranges"][1, 0]) * 6
        shared = score.copy()
        for k in np.unique(chart):
            use = chart == k
            val = area[use] @ score[use]
            if val.max() > 0:
                shared[use] = val / val.max()
        diffusion = score.copy()
        for _ in range(5):
            q = agg @ diffusion
            diffusion = (q[f[:, 0]] + q[f[:, 1]] + q[f[:, 2]]) / 3.0
        energy = (score + 0.1 * center) * 0.45 + diffusion * 0.42 + 0.74 * shared
        energy[center == 0] *= 0.42
        donor = energy.argmax(1)
        # A stable diffuse color under the texture layer. Never copy a pixel through an occluder.
        confidence = w * (agg @ score)
        prior = a["color"].astype("f")
        seed = repair_prior(prior, c, confidence, agg, f)
        albedo = diffuse(seed, c, confidence, agg, f)
        faceid = np.arange(len(f))
        conf = np.clip(score[faceid, donor] * 3.5, 0, 1)
        alpha = w[f, donor[:, None]] * conf[:, None] * 0.96
        alpha *= center[faceid, donor, None]
        albedo, report = surface_completion(
            v, f, agg, albedo, confidence, alpha, N, area
        )
        repairs.append(report)
        uv = X[ix[donor, None], f, :2]
        layer = np.column_stack(
            [donor, np.concatenate([uv, alpha[:, :, None]], axis=2).reshape(len(f), 9)]
        )
        colors.append(albedo.astype("f"))
        faces.append(layer.astype("f"))
        support.append(float(np.average((alpha.mean(1) > 0.25), weights=area)))
    metadata = read(d / "input_hashes.json")
    root = (d / "frames").resolve().parent.parent / "rgb"
    magnification = []
    for k, i in enumerate(ix):
        guide, _, _ = raster(
            [(a["xyz"][i], a["tri"], color) for a, color in zip(A, colors)]
        )
        patch = native_patch(root, metadata[i], guide, valids[k])
        if patch is None:
            ims[k] = detail(reject_glare(ims[k], guide, valids[k]), guide, valids[k])
            magnification.append(1.0)
        else:
            ims[k], zoom, shift = patch
            magnification.append(float(zoom))
            for layer in faces:
                sel = layer[:, 0] == k
                for off in (1, 4, 7):
                    layer[sel, off : off + 2] = layer[sel, off : off + 2] * zoom + shift
                    layer[sel, off + 2] = np.minimum(1, 1.23 * layer[sel, off + 2])
    out = {f"color{k}": a for k, a in enumerate(colors)}
    out.update({f"layer{k}": a for k, a in enumerate(faces)})
    np.savez(o / "atlas.npz", **out, frames=np.stack(ims), ids=ix)
    (o / "atlas.json").write_text(
        json.dumps(
            dict(
                completion=repairs,
                native_zoom=magnification,
                material=VERSION,
                hash=h,
                frames=ix.tolist(),
                sampled_surface=support,
            ),
            indent=2,
        )
    )
    print(name, np.round(support, 3), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        sample(sys.argv[1])
    else:
        with Pool(6) as pool:
            pool.map(sample, sys.argv[1:] or read("jobs.json"))
