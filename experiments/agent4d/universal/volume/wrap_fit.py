from atlas import *
from table_scene import orient
from flexible_tools import neural_smooth
from critic import save
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation


def run(name, body=None):
    d, t, o, n = inputs(name)
    a = data(o)[0] if body is None else body
    f = a["tri"]
    st, ok, r, M, S = observations(np.load(o / "observed.npz"), 0)
    M = np.asarray(M)
    w, h = np.median(r[ok, 2:4], 0)
    radius = w * 0.425
    meta = read(d / "input_hashes.json")
    root = (d / "frames").resolve().parent.parent / "rgb"
    hist = np.zeros((2, n, 3))
    base = []
    for i in range(n):
        x, y, b, l = map(int, st[i, :4])
        if not ok[i] or b < 1:
            continue
        im = frame_rgb(d, i)[y : y + l, x : x + b].astype(float)
        m = M[i, y : y + l, x : x + b] == 255
        diff = im[:, :, 0] - im[:, :, 2]
        base.extend(im[m & (np.ptp(im, 2) < 34) & (im.mean(2) > 150)][::35])
        for k, sign in enumerate((1, -1)):
            fg = ((sign * diff > 40) & m & (im.max(2) > 164)).astype("uint8")
            yy, xx = np.where(
                cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((2, 2), "uint8"))
            )
            if len(xx) > 15:
                hist[k, i] = [
                    len(xx),
                    *(np.percentile(xx + x - r[i, 0] - 1, [3, 97]) / radius),
                ]
    bg = np.median(base, 0)
    area, left, right = hist.transpose(2, 0, 1)
    edge = np.arcsin(np.clip(hist[:, :, 1:], -0.99, 0.99))
    span = np.percentile(edge[:, :, 1] - edge[:, :, 0], 97, axis=1)[:, None] * 0.5
    phi = edge.mean(2)
    phi = np.where(
        left < -0.78,
        edge[:, :, 1] - span,
        np.where(right > 0.78, edge[:, :, 0] + span, phi),
    )
    weight = np.minimum(1, area / np.maximum(area.max(1, keepdims=True), 1))
    both = weight.min(0) > 0.14
    assert both.any()
    bias = np.array([0.0, np.median((phi[1] - phi[0])[both])])
    total = weight.sum(0)
    ids = np.where(total > 0.1)[0]
    phase = ((phi - bias[:, None]) * weight).sum(0) / np.maximum(0.01, total)
    phase = median_filter(np.interp(np.arange(n), ids, phase[ids]), 5)
    yaw = smooth(phase, 1.45)
    feat = np.c_[weight.T, phi.T, r[:, 0] / w, np.linspace(-1, 1, n)]
    yaw = 0.92 * yaw + 0.08 * neural_smooth(o, 0, feat, phase[:, None], ids)[:, 0]
    V = a["xyz"][0]
    Q = orient(V, f)
    v = V @ Q.T
    v -= extent(v)[0]
    dims = np.ptp(v, 0)
    projected = np.array([np.mean(dims[[0, 2]]), dims[1]])
    v *= np.dot(projected, [w, h]) / np.dot(projected, projected)
    # Estimate radius for UV projection only. No vertex expansion or taper fit.
    rho = np.linalg.norm(v[:, [0, 2]], axis=1)
    vertical = v[:, 1] / np.ptp(v[:, 1]) + 0.5
    grid = np.linspace(0, 1, 51)
    radius_profile = np.array(
        [
            np.percentile(rho[abs(vertical - b) < 0.04], 94)
            if (abs(vertical - b) < 0.04).any()
            else np.nan
            for b in grid
        ]
    )
    valid = np.isfinite(radius_profile)
    profile = np.interp(grid, grid[valid], radius_profile[valid])
    profile *= w / (2 * max(profile))
    ang = np.arctan2(v[:, 0], -v[:, 2])
    Y = v[:, 1] / np.ptp(v[:, 1]) + 0.5
    R = Rotation.from_euler("y", -yaw).as_matrix()
    c = np.c_[smooth(r[:, :2], 1.45), np.full(n, V[:, 2].mean())]
    a.update(
        xyz=(v[None] @ R.transpose(0, 2, 1) + c[:, None]).astype("f"), center=c, R=R
    )
    np.savez(o / "object0.npz", **a)
    y, p = np.mgrid[0:1:480j, -np.pi : np.pi : 640j]
    tex = np.broadcast_to(bg, (480, 640, 3)).copy()
    donors = []
    for k in range(2):
        i = int(np.argmax(weight[k] * np.maximum(0, np.cos(phi[k]))))
        donors.append(i)
        info = meta[i]
        im = cv2.imread(str(root / info["source"]))
        py, px = info["pad"]
        s = info["scale"]
        theta = p + phi[k, i] - bias[k]
        X = r[i, 0] + np.interp(y, grid, profile) * np.sin(theta)
        Z = r[i, 1] + (y - 0.5) * h * 0.95
        patch = cv2.remap(
            im,
            ((X + 0.5 - px) / s - 0.5).astype("f"),
            ((Z + 0.5 - py) / s - 0.5).astype("f"),
            cv2.INTER_CUBIC,
        ).astype(float)
        valid = (np.cos(theta) > 0.18) & (
            M[i, np.rint(Z).astype(int), np.rint(X).astype(int)] == 255
        )
        score = (patch[:, :, 0] - patch[:, :, 2]) * (1 - 2 * k)
        # Reject neutral gripper shadow and reflections by measuring chroma
        # relative to the diffuse material instead of using absolute hue alone.
        ratio = patch / np.maximum(40, bg)
        strength = np.ptp(ratio, axis=2) / np.maximum(0.35, ratio.mean(2))
        valid &= (
            (score > 22) & (patch.max(2) > 145) & (abs(p - bias[k]) < span[k, 0] + 0.21)
        )
        valid &= (strength > 0.14) & (y > 0.035) & (y < 0.95)
        alpha = cv2.GaussianBlur(valid.astype("f"), (5, 5), 0.86)[:, :, None]
        alpha *= np.clip((strength - 0.08) / 0.14, 0, 1)[:, :, None]
        tex = tex * (1 - alpha) + alpha * patch
    tex = np.clip(tex, 0, 255).astype("uint8")
    cv2.imwrite(str(o / "unwrap.png"), tex)
    # Rasterize in angular coordinates. Attach the printing only to the exterior.
    UV = np.c_[(ang / np.pi + 1) * 960, Y * 960, -rho]
    continuous = np.ptp(ang[f], 1) < np.pi
    dep = raster([(UV, f[continuous], np.zeros_like(v))], (1922, 962))[2]
    q = UV[f].mean(1)
    px, py = np.rint(q[:, :2]).astype(int).T
    good = (
        continuous
        & (abs(q[:, 2] - dep[py, px]) < 0.008 * w)
        & (abs(unit_normals(v, f)[:, 1]) < 0.85)
    )
    layer = np.zeros((len(f), 10), "f")
    layer[:, 1:] = np.c_[(ang / np.pi + 1) * 319.5, Y * 479, np.ones(len(v))][
        f
    ].reshape(-1, 9)
    layer[~good, 3::3] = 0
    np.savez(
        o / "atlas.npz",
        color0=np.broadcast_to(bg, v.shape).astype("f"),
        layer0=layer,
        frames=tex[None],
        ids=[-1],
    )
    save(
        o / "atlas.json",
        dict(
            hash=digest(o),
            material="cylindrical",
            donors=donors,
            phase=bias.tolist(),
            yaw=yaw.tolist(),
        ),
    )
    print(donors, bias, yaw[::25], flush=True)


if __name__ == "__main__":
    run(next(iter(read("jobs.json"))))
