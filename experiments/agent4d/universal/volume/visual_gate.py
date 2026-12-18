"""Blind inspection of decoded output by a tool-only visual controller."""

from critic import query, grid, save, crop
from measure import *
from hashlib import sha256

TOOLS = [
    {
        "keep_shape": "轮廓及结构符合",
        "restore_openwork": "实心遮住了原片可见的孔隙或细长结构",
        "recover_surface": "缺块、异常穿孔或物体缺失",
        "swap_shell": "封口或开口方向错误",
        "reselect_shape": "主体形状或类型不符",
        "unknown_shape": "无法判断",
    },
    {
        "keep_profile": "曲面及边缘自然或与原片一致",
        "check_normals": "本应平滑但有明显棱面或锯齿",
        "unknown_profile": "无法判断",
    },
    {
        "keep_material": "可见表面外观一致",
        "rebake_visible": "出现异物、脏块、额外阴影或纹理贴错位置",
        "recover_print": "图案缺失或模糊",
        "unknown_material": "无法判断",
    },
    {
        "keep_motion": "运动基本一致",
        "check_tracking": "主体静止、跳动或运动不符",
        "unknown_motion": "看不清运动",
    },
]


def inspect(name, mp4, stage):
    d, t, o, n = inputs(name)
    spec = read(o / "input.json")
    db = np.load(o / "observed.npz")
    st = db["stats0"]
    cap = cv2.VideoCapture(str(mp4))
    assert cap.isOpened() and int(cap.get(7)) == n
    # Broad temporal coverage, with additional representatives of visible appearance.
    valid = np.where(st[:, 4] > 0.45 * np.percentile(st[:, 4], 80))[0]
    pool = valid[np.linspace(0, len(valid) - 1, min(44, len(valid)), dtype=int)]
    features = np.array(
        [cv2.resize(crop(frame_rgb(d, i), st[i, :4]), (24, 24)).ravel() for i in pool],
        float,
    )
    ids = [0, len(pool) - 1]
    while len(ids) < min(8, len(pool)):
        dist = np.min([np.linalg.norm(features - features[j], axis=1) for j in ids], 0)
        dist[ids] = -1
        ids.append(int(np.argmax(dist)))
    ix = sorted(map(int, pool[ids]))
    rows = []
    geo = []
    for i in ix:
        cap.set(1, i)
        ok, b = cap.read()
        assert ok

        def panel(j, side):
            view = b[j // 3 * 480 : (j // 3 + 1) * 480, j % 3 * 640 : (j % 3 + 1) * 640]
            return cv2.resize(
                view[:, 80:560], (side, side), interpolation=cv2.INTER_AREA
            )

        rows += [
            crop(b[:480, :640], st[i, :4], 244),
            panel(1, 244),
            panel(6, 244),
            panel(8, 244),
        ]
        if i in (ix[0], ix[len(ix) // 2], ix[-1]):
            geo += [crop(b[:480, :640], st[i, :4], 240)] + [
                panel(j, 240) for j in (1, 2, 3, 5, 4, 7)
            ]
    cap.release()
    images = [grid(rows[j : j + 16], 4) for j in range(0, len(rows), 16)] + [
        grid(geo, 7)
    ]
    prompt = (
        "场景："
        + spec["scene"]
        + "。建模清单："
        + str(spec["targets"])
        + "。你是独立视觉验收员。每行第1列是原片裁剪，其余列为同时刻模型。前两张按时间排列，列为原片、正、斜、反斜；末图为原片、正、后、左、右、上、下。只比较建模对象，不把夹具、操作人员、背景的缺失当成缺陷。逐项独立核对，不要假定模型正确或错误。不得提修改方案。下面四组各选一个工具ID，按组顺序输出，不能判断就用unknown。"
        + json.dumps(TOOLS, ensure_ascii=False)
        + '。只返回 {"tool":["ID","ID","ID","ID"]}。'
    )

    def valid(a):
        z = a.get("tool")
        return (
            isinstance(z, list)
            and len(z) == len(TOOLS)
            and all(isinstance(i, str) and i in opts for i, opts in zip(z, TOOLS))
        )

    q = query(Path("."), "route_only", prompt, images, valid)
    assert valid(q)
    report = dict(
        frames=ix,
        video_sha256=sha256(mp4.read_bytes()).hexdigest(),
        tools=q["tool"],
        flags=[i for i in q["tool"] if not i.startswith(("keep_", "unknown_"))],
        uncertain=[i for i in q["tool"] if i.startswith("unknown_")],
    )
    save(o / ("review_" + stage + ".json"), report)
    print(stage, report, flush=True)
    return report


if __name__ == "__main__":
    name = next(iter(read("jobs.json")))
    inspect(name, Path(sys.argv[1]) / name, sys.argv[2])
