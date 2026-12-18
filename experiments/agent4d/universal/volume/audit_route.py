from critic import query, save
from common import *
from PIL import Image
from scene_prompt import brief

name = next(iter(read("jobs.json")))
d, t, o, n = inputs(name)
spec = read(o / "input.json")
tools = {
    "identity": "several similarly shaped independent objects of different colors manipulated or stacked: verify individual color tracks, reject unrelated background and grippers before meshing",
    "transfer": "thin stacked layers picked up in packets and transferred: estimate lift, turn and landing from motion and surface support",
    "cover": "a hollow movable cover reveals a smaller object resting on a support: solve shared support and occlusion order",
    "piston": "long tube with sliding member: measure axis, extension and moving internal boundary",
    "carrier": "outer structure rotates with object inside: solve cavity and relative pose in carrier coordinates",
    "hinge": "a large panel tilts up or folds and occludes a smaller moving object: recover hinge and occlusion",
    "contact": "elongated cutting implement approaches a smaller target: preserve tip travel, depth order and interaction",
    "free": "unconstrained, independent rigid poses",
}
cap = cv2.VideoCapture("baseline/movie.mp4")
pages = []
for chunk in np.array_split(np.unique(np.linspace(0, n - 1, 12, dtype=int)), 3):
    rows = []
    for i in chunk:
        cap.set(1, int(i))
        ok, b = cap.read()
        assert ok
        rows.append(
            np.hstack(
                [
                    cv2.resize(v, (256, 192))
                    for v in [b[:480, :640], b[:480, 640:1280], b[960:, 1280:]]
                ]
            )
        )
    pages.append(Image.fromarray(np.vstack(rows)[:, :, ::-1]))
cap.release()
prompt = (
    brief(d, spec["targets"], spec)
    + " Each row is source, reconstructed front, reconstructed rear diagonal. Inspect subjects independently. The previous reconstruction may miss a subject or include a person or tool. Select one prebuilt verification and refit tool from source action and object relations. "
    + json.dumps(tools)
    + ' Reply with only {"tool":"ID"}.'
)
ans = query(Path("."), "route_only", prompt, pages, lambda a: a.get("tool") in tools)
save(o / "audit_route.json", ans)
print(name, ans, flush=True)
