from mesh_vote import *
import subprocess
from scipy.spatial import cKDTree

name = next(iter(read("jobs.json")))
d, t, o, n = inputs(name)
spec = read(o / "input.json")
db = np.load(o / "observed.npz")
out = Path("assets", Path(name).stem).absolute()
for k, row in enumerate(t):
    st = db[f"stats{k}"]
    idx = np.where(st[:, 4] > 0.55 * st[:, 4].max())[0]
    imgs = [
        crop(frame_rgb(d, i), st[i, :4])
        for i in idx[np.linspace(0, len(idx) - 1, 4, dtype=int)]
    ]
    options = {}
    for j, item in enumerate(row["anchors"]):
        if st[item["frame"], 4] <= 0:
            continue
        a = np.load(Path(item["path"]).with_suffix(".mesh.npz"))
        key = "keep_" + str(j)
        options[key] = item
        for angle in [(0, 0), (-32, 60), (85, 0), (-85, 0)]:
            b = preview(a["v"], a["f"], angle)
            cv2.putText(b, key, (4, 20), 0, 0.56, (255, 244, 130), 1, cv2.LINE_AA)
            imgs.append(b)
    panel = grid(imgs, 4)
    panel.save(o / f"views{k}.png")
    prompt = (
        spec["scene"]
        + " 只检查目标："
        + spec["targets"][k]
        + "。第一行原片，后续每行一个SAM3D网格四个视角。优先保留原片的开孔、曲面、端面和薄结构，避免遮挡物粘连，忽略材质。只从"
        + str(list(options))
        + '选最符合的工具，只输出 JSON {"tool":"ID"}。'
    )
    ans = (
        query(
            Path("."), "route_only", prompt, [panel], lambda a: a.get("tool") in options
        )
        if len(options) > 1
        else dict(tool=next(iter(options)))
    )
    item = options[ans["tool"]]
    save(o / f"choice{k}.json", dict(ans, source=item))
    print(k, ans, flush=True)
    raw = Path(item["path"])
    lod = o / f"lod{k}.npz"
    try:
        subprocess.run(
            [
                os.environ["SAM3D_PYTHON"],
                str(Path(__file__).with_name("lod.py")),
                str(raw),
                str(lod),
                "46000",
            ],
            check=True,
            timeout=350,
        )
        hi = np.load(lod)
        v = hi["v"]
        f = hi["f"]
        p = out / f"body{k}.npz"
        low = np.load(raw.with_suffix(".mesh.npz"))
        c = low["color"][cKDTree(low["v"]).query(v)[1]]
        p.symlink_to(raw)
        np.savez(
            p.with_suffix(".mesh.npz"), v=v, f=f, color=c, n=normals(v, f).astype("f")
        )
        item = dict(item, path=str(p))
    except Exception as e:
        print("fallback to cached SAM mesh", e, flush=True)
    row["anchors"] = [item]
save(out / "tracks.json", t)
