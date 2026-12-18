"""Bind fixed SAM2 track tools. No programs or parameters are accepted from the VLM."""

from critic import query, save
from common import *
from scene_prompt import brief
from bank import bank, gallery, main_piece
import re

tools = {
    "rigid": "保持刚性，平移和小角度运动",
    "rotate": "明显原地旋转的刚体，图案辅助",
    "panel": "刚性薄板大幅翻起，深度法线辅助",
    "swing": "悬挂摆动物体，遮挡时按轨迹补间",
    "insert": "移动进入容器后消失的刚体",
}


def route(d, spec, catalog, apply):
    rows = read(d / "tracks.json")
    count = len(catalog)
    opts = list(range(count))

    def decode(a):
        if type(a) != dict or set(a) != {"tool"}:
            return
        x = a["tool"]
        if isinstance(x, str):
            x = x.split(",")
        if type(x) != list or len(x) != len(spec["targets"]):
            return
        result = []
        for v in x:
            if v == "skip":
                result.append(None)
                continue
            if not isinstance(v, str) or not re.fullmatch(r"[a-z]+_\d+", v.strip()):
                return
            mode, num = v.strip().split("_")
            if mode not in tools or int(num) not in opts:
                return
            result.append((mode, int(num)))
        ids = [q[1] for q in result if q]
        if ids and len(set(ids)) == len(ids):
            return result

    prompt = (
        brief(d, spec["targets"], spec)
        + "首图原片，后续每行是同一候选轨迹的三个时刻，最右紫色标位置。只看亮区，若有混合轨迹优先选拆分后的纯净轨迹。按清单顺序每个对象只选一个工具ID。工具前缀"
        + json.dumps(tools, ensure_ascii=False)
        + "。每个前缀已经为各轨迹配置，后缀必须是图片中候选 ID "
        + str(opts)
        + '，各轨迹只能使用一次。没有对应轨迹选skip。排除手、夹具、杆、线、倒影与背景。只输出单键JSON {"tool":["rigid_0","rotate_1"]}，数组长度为'
        + str(len(spec["targets"]))
        + "。不解释，不提方案。"
    )
    ans = query(
        d,
        "route_only",
        prompt,
        gallery(apply, len(rows), count),
        lambda a: bool(decode(a)),
    )
    res = decode(ans)
    if not res:
        raise ValueError("no usable route")
    return res


def resolve(catalog, apply, rows, result):
    # Partition conflict: a mixed SAM2 proposal and one child cannot be
    # two independent bodies. Recover the complement or another moving track.
    selected = [v[1] if v else -1 for v in result]
    slots = {}
    for k, q in enumerate(selected):
        if q >= 0:
            slots.setdefault(catalog[q][0], []).append(k)
    for parent, ids in slots.items():
        if len(ids) < 2:
            continue
        mixed = [k for k in ids if catalog[selected[k]][1] is None]
        if mixed:
            other = [
                j
                for j, (p, C, _) in enumerate(catalog)
                if p == parent and C is not None and j not in selected
            ]
            for k, j in zip(mixed, other):
                l = next(z for z in ids if z != k)
                pairs = []
                for i in np.linspace(0, len(rows) - 1, 15, dtype=int):
                    r = apply(i)["masks"]
                    x, y = [
                        np.count_nonzero(cv2.imread(r[str(a)], 0))
                        for a in (j, selected[l])
                    ]
                    if x + y > 90:
                        pairs.append(min(x, y) / (x + y))
                if pairs and np.percentile(pairs, 75) > 0.20:
                    selected[k] = j
    costs = []
    samples = [apply(i) for i in np.linspace(0, len(rows) - 1, 16, dtype=int)]
    for j, (p, C, _) in enumerate(catalog):
        if C is not None or p in slots:
            continue
        v = []
        for row in samples:
            m = cv2.imread(row["masks"][str(j)], 0)
            x, y, w, h = cv2.boundingRect(m)
            if w * h > 80:
                v.append(
                    [
                        x + w / 2,
                        y + h / 2,
                        np.count_nonzero(m) / (w * h),
                        min(w, h) / max(w, h),
                        np.sqrt(w * h),
                    ]
                )
        if len(v) < 3:
            continue
        v = np.array(v)
        u = np.median(v, 0)
        travel = np.linalg.norm(np.ptp(v[:, :2], axis=0)) / u[4]
        if travel > 0.36 and u[2] > 0.45 and u[3] > 0.28:
            costs.append((u[2] * u[3] * min(1, travel), j))
    for p, ids in slots.items():
        if len(ids) < 2:
            continue
        for k in ids:
            if catalog[selected[k]][1] is not None:
                other = next(
                    (i for i in ids if i != k and catalog[selected[i]][1] is None), None
                )
                if other is not None:
                    if not costs:
                        raise ValueError("unresolved overlap")
                    best = max(costs)
                    costs.remove(best)
                    selected[k] = best[1]
    return [[r[0], j] if r else None for j, r in zip(selected, result)]


def prepare(name):
    d = Path("raw", name[:4], "trial").resolve()
    scene, *targets = read("inputs.json")[name[:4]]
    spec = dict(scene=scene, targets=targets)
    rows = read(d / "tracks.json")
    save(d / "targets.json", targets)
    (d / "intent.txt").write_text(scene)
    catalog, apply = bank(d, rows)
    if not (d / "bank_routes.json").exists():
        save(d / "bank_routes.json", route(d, spec, catalog, apply))
    result = read(d / "bank_routes.json")
    result = resolve(catalog, apply, rows, result)
    save(d / "resolved.json", result)
    print(name, result, flush=True)
    use = [i for i, r in enumerate(result) if r]
    if len(use) < len(targets):
        raise RuntimeError("missing candidate, review tracks")
    groups = [[r[1]] for r in result]
    save(d / "subject.json", dict(groups=groups, subject=targets))
    (d / "maps").mkdir(exist_ok=True)
    stats = []
    for i, row in enumerate(rows):
        # Index compact maps by ordered subject, never by the input file name.
        row = apply(i)
        m = np.stack(
            [main_piece(cv2.imread(row["masks"][str(r[1])], 0) > 127) for r in result]
        )
        if np.any(m.sum(0) > 1):
            priority = np.argsort(m.sum((1, 2)))
            occupied = np.zeros_like(m[0])
            for j in priority:
                m[j] &= ~occupied
                occupied |= m[j]
        stats.append(dict(objects=m.sum((1, 2)).tolist()))
        np.savez_compressed(d / "maps" / f"{i:04}.npz", retained=m)
    save(d / "metrics.json", stats)
    save(
        d / "subject.json",
        dict(groups=[[i] for i in use], subject=targets, source_ids=groups),
    )
    o = Path("work", name)
    o.mkdir(exist_ok=True)
    save(o / "input.json", spec)
    save(
        o / "motion.json",
        [
            dict(mode="rigid", parent=-1, spin=r[0] == "rotate", tool=r[0])
            for r in result
        ],
    )
    save(
        Path("jobs.json"),
        {
            name + ".mp4": dict(
                trial=str(d), count=len(rows), repo=str(Path("code").resolve())
            )
        },
    )


if __name__ == "__main__":
    prepare(sys.argv[1])
