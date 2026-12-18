from critic import query, save, grid, crop
from atlas import *
from film import normals


def preview(v, f, angle):
    X = v @ Rotation.from_euler("xy", angle, degrees=True).as_matrix().T
    X = (X - extent(X)[0]) * 206 + [125, 125, 0]
    N = normals(X, f)
    l = np.clip(
        132 + 86 * abs(N @ unit(np.array([0.4, 0.45, 1]))) - 0.32 * X[:, 2], 45, 248
    )
    im, id, z = raster(
        [(X, f, np.repeat(l[:, None], 3, axis=1))], (250, 250), bg=(52, 47, 43)
    )
    return im


def pick(name):
    d, t, o, n = inputs(name)
    items = t[0]["anchors"].copy()
    extra = Path("assets", Path(name).stem, "native.json")
    if extra.exists():
        items += read(extra)
    imgs = []
    opts = []
    st = np.load(o / "observed.npz")["stats0"]
    for i in np.linspace(0, n - 1, 4, dtype=int):
        imgs.append(crop(frame_rgb(d, i), st[i, :4]))
    for j, item in enumerate(items):
        p = Path(item["path"]).with_suffix(".mesh.npz")
        if not p.exists():
            raise FileNotFoundError(p)
        a = np.load(p)
        v = a["v"]
        f = a["f"]
        row = [preview(v, f, angle) for angle in [(0, 0), (-32, 60), (85, 0), (-85, 0)]]
        key = f"keep_{j}"
        for m in row:
            cv2.putText(m, key, (4, 20), 0, 0.55, (255, 244, 130), 1, cv2.LINE_AA)
        imgs.extend(row)
        opts.append(key)
    panel = grid(imgs, 4)
    panel.save(o / "candidate_views.png")
    spec = read(o / "input.json")
    prompt = (
        spec["scene"]
        + " 主体："
        + str(spec["targets"])
        + '。第一行是原片。下面每行是一个真实SAM3D几何候选的正、斜、上下视角。只比较形状和拓扑，不看颜色、文字和姿态。只选择一个保留原网格的工具ID。先确认轮廓内部的透空缝隙、细丝、镂空是否与原片对应。若为单侧开口，请检查哪端开口与哪端封闭是否符合原片姿态，并优先选择曲面平滑、无棱角及破损的候选。只返回JSON {"tool":"工具ID"}。可选'
        + str(opts)
    )
    ans = query(
        Path("."), "route_only", prompt, [panel], lambda a: a.get("tool") in opts
    )
    sel = opts.index(ans["tool"])
    save(
        o / "selected_mesh.json", dict(tool=ans["tool"], source=items[sel], items=items)
    )
    print(ans, items[sel]["path"])


if __name__ == "__main__":
    pick(next(iter(read("jobs.json"))))
