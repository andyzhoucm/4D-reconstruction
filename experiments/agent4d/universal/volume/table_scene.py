"""Persistent upright SAM 3D assets with a common world-space support plane."""

from measure import *
from critic import save
from atlas import unit_normals
from flexible_tools import neural_smooth
import itertools, hashlib


def orient(v, f):
    # Area-weighted dominant end cap normal, including the opposite cap of open shells.
    cross = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    area = np.linalg.norm(cross, axis=1)
    norm = unit(cross)
    N = norm * np.sign(norm[:, 1:2])
    mask = N[:, 1] > 0.82
    if mask.sum() < 30:
        return np.eye(3)
    a = N[mask]
    w = area[mask]
    directions = unit(
        np.c_[
            np.mgrid[-0.45:0.46:0.07, -0.55:0.56:0.07].reshape(2, -1)[0],
            np.ones(np.mgrid[-0.45:0.46:0.07, -0.55:0.56:0.07].reshape(2, -1).shape[1]),
            np.mgrid[-0.45:0.46:0.07, -0.55:0.56:0.07].reshape(2, -1)[1],
        ]
    )
    vec = directions[
        np.argmax([w @ np.clip((a @ d - 0.972) / 0.028, 0, 1) for d in directions])
    ]
    for _ in range(4):
        vec = unit((w * np.clip((a @ vec - 0.97) / 0.03, 0, 1)) @ a)
    axis = np.cross(vec, [0, 1, 0])
    return rot(unit(axis) * np.arcsin(min(1, np.linalg.norm(axis))))


def choose(d, t, k, obs, C):
    st, ok, rect, M, S = obs
    strong = ok & (st[:, 4] > 0.77 * np.percentile(st[ok, 4], 90))
    ids = np.flatnonzero(strong)
    sample = ids[np.linspace(0, len(ids) - 1, 11, dtype=int)]
    best = None
    for item in t[k]["anchors"]:
        p = Path(item["path"]).with_suffix(".mesh.npz")
        if not p.exists():
            continue
        v, f, c, N = material(p)
        R = orient(v, f)
        base = v @ R.T
        base -= extent(base)[0]
        base[:, 1] -= base[:, 1].max()
        q = base @ C.T
        xy, wh = extent(q[:, :2])
        dim = np.median(rect[strong, 2:], 0)
        scale = 0.72 * dim[1] / wh[1] + 0.28 * dim[0] / wh[0]
        x = q * scale
        terms = []
        for i in sample:
            X = x + np.r_[rect[i, :2] - xy * scale, 0.0]
            rgb, ids, _ = raster([(X, f, c)])
            mask = M[i] == 255
            common = (ids > 0) & mask
            iou = common.sum() / max(1, (mask | (ids > 0)).sum())
            err = (
                np.mean(abs(rgb[common].astype(float) - frame_rgb(d, i)[common])) / 255
                if common.any()
                else 1.0
            )
            terms.append(iou - 0.22 * err)
        score = np.mean(terms)
        if best is None or score > best[0]:
            best = (score, base * scale, R, f, c, item, p, scale, N)
    return best


def motion(obs, base, C, o, k):
    st, ok, rect, M, S = obs
    n = len(ok)
    q = base @ C.T
    b, wh = extent(q[:, :2])
    W, H = wh
    u = np.arange(n)
    stable = ok & (st[:, 2] > 0.68 * W) & (st[:, 3] > 0.7 * H)
    # Visible horizontal boundaries are unreliable in handoffs. Anchor translation
    # on coherent regions, preserving observed bottom edge during partial cover.
    x = interpolate(rect[:, 0].copy() - b[0], stable)
    y = st[:, 1] + st[:, 3] - q[:, 1].max()
    good = ok & (st[:, 3] > 0.72 * H)
    y = interpolate(y, good)
    raw = np.c_[x, y]
    feat = np.c_[u / n, x / W, y / H, np.sin(u[:, None] / n * np.arange(1, 8))]
    sm = neural_smooth(o, k, feat, raw, np.flatnonzero(stable))
    out = smooth(0.90 * raw + 0.10 * sm, 1.15)
    return out


def solve(name):
    d, t, o, n = inputs(name)
    db = np.load(o / "observed.npz")
    obs = [observations(db, j) for j in range(len(t))]
    # Estimate foreshortening from ground contacts in MoGe camera coordinates.
    values = []
    for st, ok, rect, M, S in obs:
        good = ok & (st[:, 4] > 0.63 * np.percentile(st[ok, 4], 88))
        values.append(np.c_[st[good, 5] * 640, st[good, 1] + st[good, 3]])
    values = np.vstack(values)
    beta = (
        -np.polyfit(values[:, 0], values[:, 1], 1)[0]
        if np.ptp(values[:, 0]) > 18
        else 0.2
    )
    tilt = float(np.arctan(np.clip(beta, 0.14, 0.32)))
    C = rot(np.array([tilt, 0.0, 0.0]))
    items = [choose(d, t, k, ob, C) for k, ob in enumerate(obs)]
    base = [v[1] for v in items]
    P = np.stack(
        [motion(ob, b, C, o, k) for k, (ob, b) in enumerate(zip(obs, base))], axis=1
    )
    from detach import recover
    from rest_lock import motion_blocks, reproject, verify

    lift = recover(d, obs, C, o)
    P[:, :, 1] += lift * C[1, 1]
    origin = float(np.median(P[:, :, 1]))
    P[:, :, 1] = (origin - P[:, :, 1]) / np.sin(tilt)
    # A support function in the horizontal plane, unlike a radius, accounts
    # for asymmetric handles without inflating every side of the body.
    theta = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    dirs = np.c_[np.cos(theta), np.sin(theta)]
    support = np.stack([(v[:, [0, 2]] @ dirs.T).max(0) for v in base])
    pairs = list(itertools.combinations(range(len(t)), 2))
    locked, blocks = motion_blocks(o, obs, lift, P)
    init = P.copy()
    from rest_lock import constrained

    P = constrained(P, locked, blocks, support, dirs, pairs)
    verify(P, blocks, o)
    info = []
    contact = []
    for k, (score, v, R, f, c, item, p, s, norm) in enumerate(items):
        world = v[None] + np.c_[P[:, k, 0], -lift[:, k], P[:, k, 1]][:, None, :]
        xyz = (world @ C.T + np.array([0.0, origin, 0.0])).astype("f")
        # This same transform is inverted by all inspection cameras.
        gap = ((xyz - [0, origin, 0]) @ C[:, 1]).max(1)
        contact.append(float(abs(gap + lift[:, k]).max()))
        assert contact[-1] < 0.001
        center = (xyz.min(1) + xyz.max(1)) * 0.5
        np.savez(
            o / f"object{k}.npz",
            xyz=xyz,
            R=np.tile(C @ R, (n, 1, 1)),
            color=c,
            tri=f,
            visible=obs[k][1],
            center=center,
        )
        info.append(
            dict(
                group=k,
                mesh=str(p),
                raw=item["path"],
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                anchor=item["frame"],
                mode="rigid",
                turn=False,
                parent=-1,
                faces=len(f),
                vertices=len(v),
                anchor_fit=float(score),
            )
        )
    save(o / "scene.json", info)
    save(
        o / "support.json",
        dict(
            camera=C.tolist(),
            origin=origin,
            contact_error=contact,
            angles="locked",
            frames=n,
        ),
    )
    print(name, contact, [round(x[0], 3) for x in items], flush=True)


if __name__ == "__main__":
    solve(sys.argv[1])
