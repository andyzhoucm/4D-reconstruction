import json, shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

root = Path.cwd()


def prep(i):
    p = next((root / "base/cases").glob(i + "*"))
    name = p.name
    c = root / "cases" / name
    w = c / "work" / name
    old = p / "work" / name
    for path in (w, c / "logs", c / "reports", c / "assets" / name):
        path.mkdir(parents=True, exist_ok=True)
    for f in ["code", "videos", "sam.lock", "inputs.json", "raw"]:
        (c / f).symlink_to(root / f)
    for f in (root / "work").glob("*.so"):
        (c / "work" / f.name).symlink_to(f)
    (c / "baseline").symlink_to(old)
    j = json.load(open(p / "jobs.json"))[name + ".mp4"]
    d = Path(j["trial"])
    j.update(repo=str(root / "code"))
    (c / "jobs.json").write_text(json.dumps({name + ".mp4": j}))
    for f in [
        "input.json",
        "observed.npz",
        "motion_flow.npy",
        "motion.json",
        "scene.json",
        "atlas.npz",
        "atlas.json",
        "illumination.npz",
        "support.json",
    ]:
        if (old / f).is_file():
            shutil.copy2(old / f, w / f)
    shutil.copy2(
        p / "assets" / name / "tracks.json", c / "assets" / name / "tracks.json"
    )
    print(
        name,
        j["count"],
        len(json.load(open(d / "tracks.json"))[0]["masks"]),
        flush=True,
    )


with ThreadPoolExecutor(3) as pool:
    list(pool.map(prep, Path("list").read_text().split()))
