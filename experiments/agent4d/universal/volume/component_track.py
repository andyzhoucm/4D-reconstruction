"""Propose compact color components and bind them by appearance before SAM3D."""

from critic import query, save
from common import *
from scene_prompt import brief
from PIL import Image
from scipy.optimize import linear_sum_assignment

cv2.setRNGSeed(4)
cv2.setNumThreads(1)
name = next(iter(read("jobs.json")))
d, t, o, n = inputs(name)
spec = read(o / "input.json")
N = len(spec["targets"])
root = Path("raw", name[:4], "trial").absolute()
root.mkdir(parents=True, exist_ok=True)
for f in ("frames", "depth", "flow", "tracks.json", "input_hashes.json"):
    if not (root / f).exists():
        (root / f).symlink_to(d / f)
idx = np.unique(np.linspace(0, n - 1, 24, dtype=int))


def feat(im):
    a = cv2.cvtColor(cv2.GaussianBlur(im, (7, 7), 1.6), cv2.COLOR_BGR2LAB).astype("f")
    a[:, :, 0] *= 0.45
    return a


def extract(im):
    F = feat(im)
    samples = F[::5, ::5].reshape(-1, 3).copy()
    _, _, C = cv2.kmeans(samples, 25, None, (3, 20, 0.25), 2, cv2.KMEANS_PP_CENTERS)
    props = []
    for c in C:
        m = cv2.inRange(F, c - 13, c + 13)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), "uint8"))
        num, L, T, _ = cv2.connectedComponentsWithStats(m)
        for j, (x, y, w, h, a) in enumerate(T[1:], 1):
            if (
                min(w, h) < 17
                or max(w, h) > min(im.shape[:2]) * 0.4
                or min(w, h) < 0.52 * max(w, h)
                or a < 0.64 * w * h
                or min(x, y, 640 - x - w, 480 - y - h) < 3
            ):
                continue
            color = np.median(F[y : y + h, x : x + w][L[y : y + h, x : x + w] == j], 0)
            if color[0] < 32:
                continue
            props.append((color, np.array([x, y, w, h]), a / (w * h)))
    return props


bank = []
for i in idx:
    im = frame_rgb(d, i)
    for c, b, score in extract(im):
        w, h = b[2:]
        r = np.sqrt(w * h)
        cost = [
            np.linalg.norm(q[0] - c) / 16 + abs(np.log(q[1] / r)) / 0.45 for q in bank
        ]
        if not cost or min(cost) > 1:
            bank.append([c, r, {}])
            k = len(bank) - 1
        else:
            k = np.argmin(cost)
        q = bank[k][2]
        if i not in q or score > q[i][-1]:
            q[i] = (c, b, score)
bank = sorted([q for q in bank if len(q[2]) >= 2], key=lambda q: -len(q[2]))[:18]
rows = []
entries = []
for k, (_, _, q) in enumerate(bank):
    ids = sorted(q)
    cells = []
    for i in np.array(ids)[np.linspace(0, len(ids) - 1, 3, dtype=int)]:
        im = frame_rgb(d, i)
        x, y, w, h = q[i][1]
        r = round(max(w, h) * 0.4)
        cv2.rectangle(im, (x - 2, y - 2), (x + w + 1, y + h + 1), (0, 255, 0), 1)
        cells.append(
            cv2.resize(
                im[max(0, y - r) : y + h + r, max(0, x - r) : x + w + r], (100, 100)
            )
        )
    label = np.zeros((100, 54, 3), "uint8")
    cv2.putText(label, str(k), (4, 60), 0, 1, (255, 255, 255), 2)
    rows.append(np.hstack([label, *cells]))
    entries.append(
        [
            np.median([x[0] for x in q.values()], axis=0).tolist(),
            np.median([x[1][2:] for x in q.values()], axis=0).tolist(),
            len(q),
        ]
    )
save(o / "proposals.json", entries)
cv2.imwrite(str(o / "bank.jpg"), np.vstack(rows))
pages = [
    Image.fromarray(
        np.hstack([cv2.resize(frame_rgb(d, i), (320, 240)) for i in idx[[0, 10, -1]]])[
            :, :, ::-1
        ]
    )
]
pages.extend(
    Image.fromarray(np.vstack(rs)[:, :, ::-1])
    for rs in np.array_split(rows, int(np.ceil(len(rows) / 7)))
)
prompt = (
    brief(d, spec["targets"], spec)
    + ' Select numbered tracking tools. Green rectangles show ONE candidate per row, enlarged across time. Compare colors, size in context and surface pattern. Do not select operator, reflection, background, or gripper. Assign a unique row ID per target IN ORDER. Return {"tool":[0,1,...]} using integer IDs only. Use -1 for missing.'
)


def valid(a):
    x = a.get("tool")
    return (
        isinstance(x, list)
        and len(x) == N
        and all(type(y) == int and -1 <= y < len(rows) for y in x)
        and len(set(x)) == N
    )


ans = query(Path("."), "route_only", prompt, pages, valid)["tool"]
print(name, ans, flush=True)
save(o / "selection.json", ans)
