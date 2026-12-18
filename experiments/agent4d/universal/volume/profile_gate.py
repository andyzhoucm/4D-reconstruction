from critic import *

o = Path("work", Path.cwd().name)
spec = read(o / "input.json")
d = Path("trial")
n = len(read(d / "tracks.json"))
ims = []
for k, target in enumerate(spec["targets"]):
    for i in np.linspace(0, n - 1, 4, dtype=int):
        m = np.load(d / "maps" / f"{i:04}.npz")["retained"][k]
        b = frame_rgb(d, i)
        ims.append(crop(b, cv2.boundingRect(m.astype("uint8")), 236))
opts = {
    "solid": "实心",
    "polygon4": "四边形孔",
    "polygon6": "六边形孔",
    "circle": "圆孔",
    "unknown": "没有足够观测",
}
prompt = (
    spec["scene"]
    + " 每行同一目标的不同时间，目标顺序"
    + str(spec["targets"])
    + "。根据孔洞的真实形状选择既定轮廓测量工具。侧视有透视变形，注意内侧壁和遮挡。每行只选一个。"
    + str(opts)
    + '只输出{"tool":["ID","ID","ID"]}。'
)
a = query(
    Path("."),
    "route_only",
    prompt,
    [grid(ims, 4)],
    lambda a: (
        len(a.get("tool", [])) == len(spec["targets"])
        and all(k in opts for k in a["tool"])
    ),
)
print(a)
save(Path("profiles.json"), a)
