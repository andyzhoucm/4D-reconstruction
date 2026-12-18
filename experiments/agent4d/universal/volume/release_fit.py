from mechanisms import *
from scipy.ndimage import minimum_filter, median_filter, gaussian_filter1d
from atlas import sample


def asset(k):
    item = t[k]["anchors"][0]
    a = np.load(Path(item["path"]).with_suffix(".mesh.npz"))
    v = a["v"].copy()
    v -= extent(v)[0]
    return v, a["f"], a["color"], item


def estimate(M, anchor):
    rows = []
    for mask in M:
        z = cv2.distanceTransform(mask.astype("uint8"), 2, 5)
        core = cv2.findNonZero((z > 0.45 * z.max()).astype("uint8"))
        box = cv2.minAreaRect(core)
        ax = cv2.boxPoints(box)
        vec = np.diff(ax, axis=0)
        h = vec[np.argmax(np.linalg.norm(vec, axis=1))]
        angle = np.arctan2(-h[0], h[1])
        angle = (angle + np.pi / 2) % np.pi - np.pi / 2
        w, l = sorted(box[1])
        cx, cy = box[0]
        # Ignore a numerically unstable direction until the aspect is informative.
        rows.append([cx, cy, w, l, angle, float(z.max())])
    r = np.array(rows)
    r[:, 4] = np.unwrap(2 * r[:, 4]) * 0.5
    r[:, 4] -= round(r[anchor, 4] / np.pi) * np.pi
    roll = r[:, 4] * np.clip((r[:, 3] / r[:, 2] - 1.3) / 0.7, 0, 1)
    r[:, 4] = roll
    z = learned(1, median_filter(r, (3, 1)))
    width = z[:, 2] / max(1, z[anchor, 2])
    yaw = np.arccos(np.clip(width, 0.02, 1))
    # An elongated footprint on the support constrains the final surface normal.
    flat = np.clip((abs(z[:, 4]) - 0.62) / 0.79, 0, 1)
    yaw = yaw * (1 - flat) + flat * np.pi / 2
    # Sign follows the observed rotation of the local up vector.
    sign = -np.sign(z[:, 4].sum()) or 1.0
    yaw = gaussian_filter1d(yaw * sign, 0.62, mode="nearest")
    roll = z[:, 4] * (1 - flat) - sign * flat * np.pi / 2
    R = mat("z", roll) @ mat("y", yaw)
    center = z[:, :2] + obs[1][2][anchor, :2] - z[anchor, :2]
    return center, R, flat, z


def tube(path, r):
    # Elliptical ribbon, closed cross section, capped where the observation ends.
    sides = 10
    ang = np.arange(sides) * 2 * np.pi / sides
    tangent = unit(np.gradient(path, axis=0))
    b = unit(np.cross(tangent, [0, 0, 1]))
    z = unit(np.cross(tangent, b))
    v = path[:, None] + r * (
        np.cos(ang)[None, :, None] * b[:, None]
        + 0.36 * np.sin(ang)[None, :, None] * z[:, None]
    )
    F = []
    length = len(path)
    for j in range(length - 1):
        for i in range(sides):
            a = sides * j + i
            q = sides * j + (i + 1) % sides
            F.extend([[a, q, q + sides], [a, q + sides, a + sides]])
    end = (length - 1) * sides
    for i in range(1, sides - 1):
        F.extend([[0, i + 1, i], [end, end + i, end + i + 1]])
    return v.reshape(-1, 3), np.array(F, "i")


def straps(M, A, center, flat, z, width, front):
    # Follow the thin runs outside the eroded core. Both endpoints share
    # attachment points in local coordinates on the moving object.
    radius = 0.039 * width
    N = 45
    u = np.linspace(0, 1, N)
    theta = np.linspace(0, np.pi, N)
    host = A[0]
    child = A[1]
    s = np.sign(np.median(center[:, 0] - host["center"][:, 0])) or 1
    safe = minimum_filter(front, size=int(2 * radius) + 8)
    series = []
    colors = []
    frame_rgb_cached = [frame_rgb(d, i) for i in range(n)]
    for i, m in enumerate(M):
        P = child["center"][i]
        R = child["R"][i]
        X = P[0]
        Y = P[1]
        yy, xx = np.where(m)
        pieces = []
        for sign in [-1, 1]:
            # Distances are relative to the direction in which the rigid core travels.
            span = np.percentile(sign * (xx - X), 99.6)
            samples = np.linspace(0, span, 55)
            obsx = []
            obsy = []
            for j, x in enumerate(X + sign * samples):
                sel = abs(xx - x) < 2
                cut = np.sort(yy[sel])
                runs = np.split(cut, np.where(np.diff(cut) > 3)[0] + 1)
                thin = [
                    q for q in runs if len(q) > 3 and 3 <= np.ptp(q) < 0.195 * width
                ]
                if (
                    len(thin) < 2
                    or np.median(thin[-1]) - np.median(thin[0]) < 0.16 * width
                ):
                    continue
                obsx.append(samples[j])
                obsy.append([np.median(thin[0]), np.median(thin[-1])])
                colors.extend(frame_rgb_cached[i][yy[sel], xx[sel]][::8])
            # A narrowing silhouette contains very little evidence for extending a loop.
            confidence = np.clip((len(obsx) - 2) / 6, 0, 1) * (1 - flat[i])
            root = np.array(
                [
                    P
                    + R
                    @ np.array([sign * 0.222 * width, b * width * 0.146, 0.07 * width])
                    for b in [-1, 1]
                ]
            )
            base = root[0] * (1 - u[:, None]) + root[1] * u[:, None]
            out = base.copy()
            if len(obsx) > 2:
                dist = np.sin(theta) * max(obsx)
                x = X + sign * dist
                y1, y2 = [np.interp(dist, obsx, np.array(obsy)[:, k]) for k in [0, 1]]
                y = (y1 + y2) * 0.5 - (y2 - y1) * 0.5 * np.tanh(np.cos(theta) * 4.5)
                out[:, :2] = np.c_[x, y]
                out[:, 2] = np.minimum(-4, base[:, 2] + width * 0.44 * np.sin(theta))
            # Fold low-evidence slack beside the child instead of extending a free end.
            slack = base + np.sin(theta[:, None]) * (
                R @ np.array([sign * 0.22 * width, 0, 0.025 * width])
            )
            if sign == -s:
                # Raised segment between a landed article and the nearest visible support.
                tail = (yy < Y - 0.34 * width) & (sign * (xx - X) > -0.04 * width)
                if tail.sum() > 10:
                    ty = np.percentile(yy[tail], 3)
                    tx = np.median(xx[tail & (yy < ty + 0.11 * width)])
                    delta = np.array([tx - X, ty - Y, 0.0])
                    arch = base + np.sin(theta[:, None]) * delta
                    arch[:, 2] += np.sin(theta) * width * 0.20
                    slack = slack * (1 - flat[i]) + arch * flat[i]
            weight = np.clip(np.sin(theta) * 3, 0, 1) * confidence
            curve = out * weight[:, None] + slack * (1 - weight[:, None])
            # Wrap the observed outward turn around the actual host silhouette.
            # Release a loop when its observed span contracts away from that edge.
            yq = np.rint(curve[:, 1]).astype(int).clip(0, 479)
            xs = np.arange(front.shape[1])
            rim = np.max(np.where(np.isfinite(front[yq]), sign * xs, -np.inf), axis=1)
            rim = np.where(np.isfinite(rim), rim, sign * X + span)
            extra = sign * X + span - rim
            proximity = np.clip(1 + extra / (width * 0.17), 0, 1) * (1 - flat[i])
            proximity *= np.clip((span / width - 0.32) / 0.24, 0, 1)
            blend = np.sin(theta) ** 6 * proximity
            curve[:, 0] = (
                curve[:, 0] * (1 - blend) + sign * (rim + radius * 2.8) * blend
            )
            curve[:, 2] = curve[:, 2] * (1 - blend)
            if flat[i] > 0.25 and sign == -s:
                # Once the child is on the floor, lift only the measured slack.
                region = (yy < Y - 0.31 * width) & (sign * (xx - X) > -0.06 * width)
                if region.sum() > 20:
                    top = np.percentile(yy[region], 4)
                    target = Y + np.sin(theta) * (top - Y)
                    xc = np.array(
                        [
                            np.median(xx[region & (abs(yy - iy) < 5)])
                            if np.any(region & (abs(yy - iy) < 5))
                            else X
                            for iy in target
                        ]
                    )
                    mix = flat[i] * np.sin(theta) ** 0.54
                    curve[:, 0] = (
                        curve[:, 0] * (1 - mix)
                        + (xc - 2 * radius * np.cos(theta)) * mix
                    )
                    curve[:, 1] = curve[:, 1] * (1 - mix) + target * mix
                    curve[:, 2] = curve[:, 2] * (1 - mix) - mix * width * 0.13
            curve = gaussian_filter1d(curve, 1.65, axis=0, mode="nearest")
            curve[[0, -1]] = root
            pieces.append(curve)
        series.append(pieces)
    curves = gaussian_filter1d(np.array(series), 0.62, axis=0, mode="nearest")
    # Enforce clearance for the complete swept path of the strap, including
    # the transition between tracked poses. Never move either rigid object.
    for step in range(2):
        for i in range(n - 1):
            for t0 in np.linspace(0, 1, 11):
                p = (1 - t0) * curves[i] + t0 * curves[i + 1]
                x, y = np.rint(p[:, :, :2]).astype(int).transpose(2, 0, 1)
                lim = safe[y.clip(0, 479), x.clip(0, 639)] - 3.0
                shift = np.maximum(0, p[:, :, 2] - lim)
                curves[i, :, :, 2] -= shift * (1 - t0) / ((1 - t0) ** 2 + t0**2)
                curves[i + 1, :, :, 2] -= shift * t0 / ((1 - t0) ** 2 + t0**2)
    z0 = curves[:, :, :, 2]
    z0[:] = np.minimum(z0, gaussian_filter1d(z0, 1.4, axis=2))
    meshes = []
    for c in curves:
        vs = []
        fs = []
        for p in c:
            v, f = tube(p, radius)
            fs.append(f + len(vs) * len(v))
            vs.append(v)
        meshes.append(np.vstack(vs))
    return (
        np.stack(meshes).astype("f"),
        np.vstack(fs),
        np.median(colors, axis=0) if colors else np.median(child["color"], 0),
    )


def run():
    M = [np.load(d / f"group1_{i}.npy")[0] > 0 for i in range(n)]
    v, f, c, item = asset(0)
    r = obs[0][2]
    v *= np.percentile(r[:, 3], 90) / np.ptp(v[:, 1])
    pos = np.r_[np.median(r[:, :2], 0), 0]
    main = body(v, f, c, pos)
    front = raster([(main["xyz"][0], f, c)])[2]
    v, f, c, item = asset(1)
    anchor = item["frame"]
    w, h = obs[1][2][anchor, 2:]
    v *= np.mean([w, h]) / np.mean(np.ptp(v[:, :2], 0))
    xy, R, flat, z = estimate(M, anchor)
    # Estimate camera elevation using the height residual at floor contact.
    P = np.c_[xy, np.zeros(n)]

    def footprint_angle(s):
        g = np.array([0.0, np.cos(s), np.sin(s)])
        close = flat > 0.6
        if not close.any():
            return np.inf
        W = mat("x", flat * s) @ R
        contact_y = (
            (main["xyz"][0] @ g).max()
            - ((v @ W.transpose(0, 2, 1)) @ g).max(1)
            + np.ptp(main["xyz"][0, :, 2]) * 0.74 * g[2]
        ) / g[1]
        return np.mean(abs(contact_y[close] - xy[close, 1]))

    slope = min(np.linspace(0, 0.36, 25), key=footprint_angle)
    g = np.array([0.0, np.cos(slope), np.sin(slope)])
    print("gravity", g)
    R = mat("x", flat * slope) @ R
    V = v @ R.transpose(0, 2, 1)
    floor = (main["xyz"][0] @ g).max()
    earth = (floor - (V @ g).max(1) + np.ptp(main["xyz"][0, :, 2]) * 0.74 * g[2]) / g[1]
    P[:, 1] = np.minimum(P[:, 1], earth) * (1 - flat) + flat * earth
    for i in range(n):
        q = V[i].copy() + P[i]
        q[:, 2] *= -1
        back = raster([(q, f, c)])[2]
        lim = np.min(front + back)
        P[i, 2] = min(lim - 3.0, -np.ptp(main["xyz"][0, :, 2]) * 0.34)
    P[:, 2] = np.minimum(P[:, 2], smooth(P[:, 2], 0.96))
    # Swept depth separation of independently tracked cores.
    for i in range(n - 1):
        for t0 in (0.25, 0.5, 0.75):
            q = V[i] * (1 - t0) + V[i + 1] * t0 + P[i] * (1 - t0) + P[i + 1] * t0
            q[:, 2] *= -1
            gap = np.min(front + raster([(q, f, c)])[2])
            if gap < 2:
                P[i : i + 2, 2] -= 2 - gap
    earth = (floor - (V @ g).max(1) - P[:, 2] * g[2]) / g[1]
    P[:, 1] = np.minimum(P[:, 1], earth) * (1 - flat) + flat * earth
    A = [main, body(v, f, c, P, R)]
    commit(A, ["SAM 3D Objects"] * 2, False)
    sample(name)
    db2 = dict(np.load(o / "atlas.npz"))
    a = A[1]
    X = a["xyz"][anchor]
    im = frame_rgb(d, anchor)
    m = obs[1][3][anchor] == 255
    dep = raster([(X, f, c)])[2]
    p = X[f].mean(1)
    x, y = np.rint(p[:, :2]).astype(int).T
    good = m[y, x] & (abs(p[:, 2] - dep[y, x]) < 3)
    layer = db2["layer1"]
    layer[good, 0] = len(db2["frames"])
    uv = layer[:, 1:].reshape(-1, 3, 3)
    uv[good, :, :2] = X[f[good], :2]
    uv[good, :, 2] = 1
    db2["frames"] = np.concatenate([db2["frames"], im[None]])
    db2["ids"] = np.append(db2["ids"], anchor)
    W, F, color = straps(M, A, xy, flat, z, w, front)
    count = len(v)
    a["xyz"] = np.concatenate([a["xyz"], W], axis=1)
    a["tri"] = np.vstack([f, F + count]).astype("i")
    a["color"] = np.vstack([c, np.tile(color, (W.shape[1], 1))]).astype("f")
    np.savez(o / "object1.npz", **a)
    db2["layer1"] = np.vstack([layer, np.zeros((len(F), 10), "f")])
    db2["color1"] = np.vstack([db2["color1"], np.tile(color, (W.shape[1], 1))]).astype(
        "f"
    )
    np.savez(o / "atlas.npz", **db2)
    info = read(o / "scene.json")
    info[1].update(
        mode="flexible_link",
        faces=len(a["tri"]),
        vertices=a["xyz"].shape[1],
        core_vertices=count,
    )
    save(o / "scene.json", info)
    cfg = read(o / "atlas.json")
    cfg.update(hash=digest(o))
    save(o / "atlas.json", cfg)
    save(
        o / "pose_evidence.json",
        dict(
            flat=flat.tolist(),
            angles=np.degrees(z[:, 4]).tolist(),
            floor_gap=(earth - P[:, 1]).tolist(),
        ),
    )
    print("angles", np.degrees(z[:, 4]).round(), flat.round(2), flush=True)


if __name__ == "__main__":
    run()
