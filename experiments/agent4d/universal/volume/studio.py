"""Multi-camera diagnostics with a persistent texture atlas and fixed scale per camera."""

from film import angles, rotations, normals
from atlas import *
from multiprocessing import Pool
import subprocess, hashlib, traceback

lib = ct.CDLL(str(Path("work/texture.so").resolve()))
lib.paint.restype = None
lib.shade.restype = None
ptr = lambda a: ct.c_void_p(a.ctypes.data)
ss = 1.5


def backdrop(w, h):
    y, x = np.ogrid[-1 : 1 : h * 1j, -1 : 1 : w * 1j]
    fall = np.exp(-((y + 0.25) ** 2 * 0.9 + (x + 0.1) ** 2) * 1.12)
    return np.uint8([44, 37, 32] + fall[:, :, None] * [31, 30, 29])


def start(name):
    global \
        d, \
        out, \
        xyz, \
        faces, \
        colors, \
        offset, \
        scale, \
        meta, \
        n, \
        hashes, \
        layers, \
        tex, \
        bg, \
        weights, \
        lighting
    d, tracks, out, n = inputs(name)
    hashes = digest(out)
    assert read(out / "atlas.json")["hash"] == hashes
    A = data(out)
    xyz = [u["xyz"] for u in A]
    faces = [np.ascontiguousarray(u["tri"], "i") for u in A]
    if (out / "support.json").exists():
        plane = read(out / "support.json")
        xyz = [
            ((x - [0, plane["origin"], 0]) @ np.array(plane["camera"])).astype("f")
            for x in xyz
        ]
    with np.load(out / "atlas.npz") as db:
        layers = [np.ascontiguousarray(db[f"layer{k}"], "f") for k in range(len(A))]
        colors = [db[f"color{k}"] for k in range(len(A))]
        tex = np.ascontiguousarray(db["frames"], "uint8")
    lighting = {}
    global reflective, normal_fields
    reflective = read(out / "atlas.json").get("material") == "reflective"
    if (out / "illumination.npz").exists():
        light = dict(np.load(out / "illumination.npz"))
        if light["hash"].tolist() == hashes:
            for k, f in enumerate(faces):
                if f"color{k}" not in light:
                    continue
                w = light[f"alpha{k}"]
                lighting[k] = (light[f"color{k}"], w[:, None])
                layers[k][:, [3, 6, 9]] *= 1.0 - w[f] * 0.88
    normal_fields = {}
    if read(out / "atlas.json").get("material") == "cylindrical":
        from shading import continuous_normals

        for j, a in enumerate(A):
            normal_fields[j] = (
                continuous_normals(xyz[j][0], faces[j]),
                a["R"] @ a["R"][0].T,
            )
    meta = read(d / "input_hashes.json")
    weights = [accumulation(f, len(c)) for f, c in zip(faces, colors)]
    # Lock all eight cameras to full-sequence extrema. Camera tracking would
    # suppress visible subject motion.
    lo = np.full((n, 8, 2), np.inf)
    hi = -lo
    for v in xyz:
        for k, R in enumerate(rotations):
            for j in range(2):
                a = v @ R[j].astype("f")
                lo[:, k, j] = np.minimum(lo[:, k, j], a.min(1))
                hi[:, k, j] = np.maximum(hi[:, k, j], a.max(1))
    center = 0.5 * (lo + hi)
    mean = 0.5 * (lo.min(0) + hi.max(0))

    joined = np.broadcast_to(mean, center.shape).copy()
    radius = np.maximum(hi - joined, joined - lo).max(0)
    scale = np.min([590, 428] / (2 * radius), axis=1)
    scale = np.minimum(scale, 1.68 * np.median(scale))
    offset = [320.0, 240.0] - joined * scale[None, :, None]
    bg = backdrop(round(640 * ss), round(480 * ss))


def render(i):
    img = frame_rgb(d, i)
    y, x = meta[i]["pad"]
    w, h = meta[i]["size"]
    s = meta[i]["scale"]
    img[:y] = 0
    img[y + round(h * s) :] = 0
    img[:, :x] = 0
    img[:, x + round(w * s) :] = 0
    panels = [img]
    N = []
    for v, f, wt in zip(xyz, faces, weights):
        if len(N) in normal_fields:
            ref, rel = normal_fields[len(N)]
            N.append(ref @ rel[i].T)
            continue
        # Area-aware normals with mild smoothing. Keep silhouettes unchanged.
        norm = normals(v[i], f).astype("f")
        norm = unit(norm + 0.58 * (wt @ norm[f].mean(1)))
        N.append(norm)
    height, width = bg.shape[:2]
    for k, R in enumerate(rotations):
        im = bg.copy()
        z = np.full((height, width), np.inf, "f")
        for j, (v, f, c, norm, layer) in enumerate(zip(xyz, faces, colors, N, layers)):
            if j in lighting:
                col, w = lighting[j]
                c = c * (1 - 0.91 * w) + col[i] * (0.91 * w)
            p = v[i] @ R.T * scale[k] * ss
            p[:, :2] += offset[i, k] * ss
            view = norm @ R.T
            view *= np.where(view[:, 2:] > 0, -1, 1)
            key = np.maximum(0, view @ unit(np.array([-0.38, -0.58, -0.72])))
            rim = (1.0 - abs(view[:, 2])) ** 3
            light = 0.79 + 0.242 * key + 0.065 * rim + 0.035 * np.maximum(0, view[:, 0])
            if reflective:
                ray = 2 * view * view[:, 2:] - [0.0, 0.0, 1.0]
                band = np.exp(-(((ray[:, 1] - 0.42) / 0.21) ** 2))
                light = 0.31 + 0.42 * key + 0.46 * rim + 0.63 * band + 0.84 * key**28
            vert = np.ascontiguousarray(np.column_stack([p, c, light]), "f")
            lib.paint(
                width, height, len(f), *[ptr(a) for a in (vert, f, z, im, layer, tex)]
            )
        assert (
            np.isfinite(z).any()
            and not np.isfinite(z[[0, -1]]).any()
            and not np.isfinite(z[:, [0, -1]]).any()
        )
        lib.shade(width, height, ptr(z), ptr(im))
        panels.append(
            cv2.resize(im, (640, 480), interpolation=cv2.INTER_AREA) if ss != 1 else im
        )
    frame = np.vstack([np.hstack(panels[j : j + 3]) for j in (0, 3, 6)])
    frame[479:481] = frame[959:961] = 27
    frame[:, 639:641] = frame[:, 1279:1281] = 27
    return frame


def slot(i):
    cache[i % capacity] = render(i)
    return i


def stream(path, n):
    import multiprocessing as mp, time

    global cache, capacity
    workers = int(os.getenv("VIEW_WORKERS", "10"))
    capacity = workers * 2
    buf = mp.RawArray("B", capacity * 1440 * 1920 * 3)
    cache = np.frombuffer(buf, dtype="uint8").reshape(capacity, 1440, 1920, 3)
    args = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "1920x1440",
        "-r",
        "12",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "6",
        "-preset",
        "veryfast",
        "-crf",
        "15",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    t = time.monotonic()
    with (
        mp.get_context("fork").Pool(workers) as pool,
        subprocess.Popen(args, stdin=subprocess.PIPE) as proc,
    ):
        pending = [pool.apply_async(slot, (i,)) for i in range(min(n, capacity))]
        for i in range(n):
            j = i % capacity
            assert pending[j].get(timeout=150) == i
            proc.stdin.write(memoryview(cache[j]).cast("B"))
            if i + capacity < n:
                pending[j] = pool.apply_async(slot, (i + capacity,))
            if i % 60 == 0:
                print(i, round(time.monotonic() - t, 2), flush=True)
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("encoder")
    print("encode_sec", round(time.monotonic() - t, 3), flush=True)


@exclusive
def movie(name):
    start(name)
    audit = read(out / "blender.json")["summary"]
    assert [a["sha256"] for a in audit["topology"]] == hashes and audit[
        "frame_count"
    ] == n
    path = out / "movie.mp4"
    stream(path, n)
    cap = cv2.VideoCapture(str(path))
    assert cap.get(5) == 12
    for i in range(n):
        ok, img = cap.read()
        assert ok and img.shape == (1440, 1920, 3)
    assert not cap.read()[0]
    cap.release()
    report = dict(
        frames=n,
        fps=12,
        source_model="SAM 3D Objects",
        object_files_sha256=hashes,
        scale=scale.tolist(),
        atlas=read(out / "atlas.json"),
        offset=offset.tolist(),
        views=angles,
        physics=audit,
    )
    (out / "verification.json").write_text(json.dumps(report, indent=2))
    os.link(path, Path(os.environ.get("PUBLISH_DIR", "videos")) / name)
    print(name, "verified", n, audit["screen"], flush=True)


if __name__ == "__main__":
    jobs = read("jobs.json")
    if not os.getenv("EXTRA_RENDERER"):
        Path("STATE").write_text("running\n")
    for name in sys.argv[1:] or jobs:
        if (Path("videos") / name).exists():
            continue
        try:
            movie(name)
        except Exception:
            traceback.print_exc()
    if not os.getenv("EXTRA_RENDERER"):
        Path("STATE").write_text(
            "complete\n"
            if all((Path("videos") / m).exists() for m in jobs)
            else "incomplete\n"
        )
