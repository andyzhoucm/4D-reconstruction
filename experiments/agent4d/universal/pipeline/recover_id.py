from gate import *


def recover(c):
    name = c.name
    for _ in range(720):
        if (c / "reviewed").exists():
            break
        time.sleep(5)
    if not hits(report(c)):
        return
    p = setup(c, "swept")
    w = p / "work" / name
    old = c / "work" / name
    if not (p / "first").exists():
        (p / "first").symlink_to(old)
    for f in ["atlas.npz", "observed.npz", "motion.json"]:
        shutil.copy2(old / f, w / f)
    run(p, "swept_recover")
    run(p, "audit_all")
    a = report(p)
    print(name, "hits", hits(a), flush=True)
    if hits(a):
        return
    run(p, "stability")
    run(p, "studio", name + ".mp4")
    run(p, "visual_gate", "videos", "post")
    for _ in range(10):
        if (B / "diagnostics" / (name + ".json")).exists():
            break
        time.sleep(1)
    publish(p, "bidirectional_swept")


if __name__ == "__main__":
    with cf.ThreadPoolExecutor(2) as pool:
        list(
            pool.map(
                recover,
                [
                    c
                    for c in (B / "cases").iterdir()
                    if read(c / "work" / c.name / "audit_route.json")["tool"]
                    == "identity"
                ],
            )
        )
