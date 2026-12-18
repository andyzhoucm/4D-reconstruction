from measure import *
from critic import save


def ground_tracks(o, A, tools):
    # Require at least two rigid bodies and a shared image-space support band.
    if len(A) < 2 or any(t not in ("rigid", "rotate") for t in tools):
        return False
    db = np.load(o / "observed.npz")
    obs = [observations(db, k) for k in range(len(A))]
    floor = []
    for st, ok, rect, M, S in obs:
        y = st[:, 1] + st[:, 3]
        seen = ok & (st[:, 4] > 0.51 * np.percentile(st[ok, 4], 85))
        h = np.median(st[seen, 3])
        if np.ptp(np.percentile(y[seen], [8, 92])) > 0.54 * h:
            return False
        floor.append([np.median(y[seen]), h])
    if np.ptp(np.array(floor)[:, 0]) > 0.57 * np.median(np.array(floor)[:, 1]):
        return False
    for k, (a, (st, ok, rect, M, S)) in enumerate(zip(A, obs)):
        X = a["xyz"].astype(float)
        R = a["R"]
        t = X.mean(1)
        local = (X - t[:, None]) @ R
        wh = np.percentile(st[ok, 2:4], 76, axis=0)
        good = ok & (st[:, 4] > 0.71 * np.percentile(st[ok, 4], 82))
        stable = ortho(np.median(R[good], axis=0))
        rv = rvec(R @ stable.T)
        # A stationary support excludes rolling and pitching caused by truncation.
        rv[:, [0, 2]] = np.clip(rv[:, [0, 2]], -0.04, 0.04)
        if tools[k] != "rotate":
            rv[:, 1] = np.clip(rv[:, 1], -0.12, 0.12)
        R = rot(smooth(interpolate(rv, good), 2.0)) @ stable
        body = local @ R.transpose(0, 2, 1)
        x = rect[:, 0] - 0.5 * (body[:, :, 0].min(1) + body[:, :, 0].max(1))
        valid = ok & (st[:, 2] > 0.57 * wh[0])
        x = interpolate(x, valid)
        t[:, 0] = smooth(0.65 * x + 0.35 * t[:, 0], 1.0)
        reliable = ok & (st[:, 3] > 0.72 * wh[1])
        bottom = st[:, 1] + st[:, 3]
        y = bottom - body[:, :, 1].max(1)
        t[:, 1] = smooth(interpolate(y, reliable), 1.3)
        a["xyz"] = (body + t[:, None]).astype("f")
        a["R"] = R
    return True
