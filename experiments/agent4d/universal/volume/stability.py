from measure import *
from critic import save


def validate(name):
    d, t, o, n = inputs(name)
    A = data(o)
    b = read(o / "blender.json")["summary"]
    from atlas import digest

    assert b["frame_count"] == n and [a["sha256"] for a in b["topology"]] == digest(o)
    errors = []
    metrics = {}
    if b["screen"] != "no_detected_intersection":
        errors.append("BVH or topology")
    db = np.load(o / "observed.npz")
    support = read(o / "support.json") if (o / "support.json").exists() else None
    contact = np.load(o / "contact.npz") if (o / "contact.npz").exists() else None
    ix = np.unique(np.linspace(0, n - 1, min(45, n), dtype=int))
    ids = np.array([proj(A, i)[1] for i in ix])
    for k, a in enumerate(A):
        st, ok, rect, M, S = observations(db, k)
        size = np.median(rect[ok, 2:].max(1))
        high = ok & (st[:, 4] >= 0.65 * np.percentile(st[ok, 4], 85))
        iou = []
        for j, i in enumerate(ix):
            if not high[i]:
                continue
            p = ids[j] == k + 1
            m = M[i] == 255
            iou.append(float((p & m).sum() / max(1, (p | m).sum())))
        visible = float(np.mean(iou)) if iou else 0.0
        if visible < 0.54:
            errors.append(f"projection {k}")
        X = a["xyz"]
        p = X.mean(1)
        rotations = a["R"]
        rest = high & (
            np.linalg.norm(rect[:, :2] - np.roll(rect[:, :2], 1, axis=0), axis=1)
            < max(1.5, 0.028 * size)
        )
        rest[:1] = False
        rest &= np.roll(high, 1)
        rest = median_filter(rest.astype(int), size=5) > 0
        speed = np.linalg.norm(np.diff(p, axis=0), axis=1) / size
        angle = np.degrees(
            np.linalg.norm(
                rvec(rotations[1:] @ rotations[:-1].transpose(0, 2, 1)), axis=1
            )
        )
        extent3 = np.linalg.norm(X[:, ::16] - p[:, None], axis=2).mean(1)
        drift = float(np.ptp(extent3) / np.mean(extent3))
        quiet = rest[1:] & rest[:-1]
        jitter = float(np.percentile(speed[quiet], 95)) if quiet.any() else None
        wobble = float(np.percentile(angle[quiet], 95)) if quiet.any() else None
        if read(o / "scene.json")[k]["mode"] == "rigid":
            if jitter is not None and jitter > 0.085:
                errors.append(f"rest drift {k}")
            if (
                wobble is not None
                and wobble > 4.5
                and not read(o / "scene.json")[k].get("turn")
            ):
                errors.append(f"angular jitter {k}")
            if drift > 0.07:
                errors.append(f"rigid scale {k}")
        gap = None
        if support:
            normal = np.array(support["camera"])[:, 1]
            floor = ((X - [0, support["origin"], 0]) @ normal).max(1)
            if (o / "lift.npy").exists():
                lift = np.load(o / "lift.npy")[:, k]
                if np.any(floor > 0.05):
                    errors.append(f"penetration {k}")
                if lift.max() > 0 and -floor.min() < 0.6 * lift.max():
                    errors.append(f"suppressed lift {k}")
                floor = floor[lift == 0]
            if contact is not None:
                parent = contact["parent"][k]
                on = contact["rest"][k].copy()
                for j in range(len(A)):
                    ind = parent == j
                    if not ind.any():
                        continue
                    base = (A[j]["xyz"][ind] - [0, support["origin"], 0]) @ support[
                        "camera"
                    ]
                    floor[ind] -= base[:, :, 1].min(1)
                    world = (X[ind] - [0, support["origin"], 0]) @ support["camera"]
                    span = np.minimum(base.max(1), world.max(1)) - np.maximum(
                        base.min(1), world.min(1)
                    )
                    if ((span[:, [0, 2]].min(1) < 0) & on[ind]).any():
                        errors.append(f"no footprint overlap {k}")
                floor = floor[on]
            gap = float(np.max(abs(floor))) if len(floor) else None
            if gap is not None and gap > max(0.5, 0.013 * size):
                errors.append(f"contact {k}")
        metrics[k] = dict(
            iou=round(visible, 3),
            rest_p95=jitter,
            angle_p95=wobble,
            radius_drift=drift,
            max_rest_gap=gap,
        )
    result = dict(
        frames=n,
        metrics=metrics,
        issues=errors,
        collision_frames=b["collision_frames"],
        substep_collisions=b["substep_collisions"],
    )
    save(o / "checks.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    validate(next(iter(read("jobs.json"))))
