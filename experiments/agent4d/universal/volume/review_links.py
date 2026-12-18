from mechanisms import *
from critic import grid, crop, query


def review(folder, tag):
    spec = read(o / "input.json")
    seq = []
    cap = cv2.VideoCapture(str(folder / name))
    for i in np.linspace(0, n - 1, 8, dtype=int):
        cap.set(1, int(i))
        ok, frame = cap.read()
        assert ok
        mask = np.maximum.reduce(
            [np.load(Path("trial", f"group{k}_{i}.npy"))[0] > 0 for k in range(len(t))]
        )
        seq.append(crop(frame[:480, :640], cv2.boundingRect(mask.astype("uint8")), 252))
        for j in (1, 3, 4, 6):
            u, v = 480 * (j // 3), 640 * (j % 3)
            seq.append(cv2.resize(frame[u : u + 480, v + 80 : v + 560], (252, 252)))
    cap.release()
    choices = {
        "independent_fit": "不同部件之间的间距或相对倾角不符，连接过强或分离",
        "recover_link": "原片中的细连接结构在模型中缺失",
        "fit_landing": "末尾物体支撑面或落地姿态不一致",
        "pass": "以上均无可见异常",
        "uncertain": "无法确定",
    }
    prompt = (
        spec["scene"]
        + "。第一列为原片，其余为同一时刻模型正面、侧面、顶面和斜视。对比首尾的相对运动、接触与倾斜变化，检查主体之间的细连接结构。忽略工具、手、背景。只选择观察证据支持的现有工具，可多选，pass或uncertain必须单独选择。"
        + str(choices)
        + '。只返回 {"tool":["ID"]}。'
    )
    ans = query(
        Path("."),
        "route_only",
        prompt,
        [grid(seq[:20], 5), grid(seq[20:], 5)],
        lambda q: (
            isinstance(q.get("tool"), list)
            and len(q["tool"]) > 0
            and all(k in choices for k in q["tool"])
        ),
    )
    print(ans)
    save(o / f"detail_{tag}.json", ans)


if __name__ == "__main__":
    review(Path(sys.argv[1]), sys.argv[2])
