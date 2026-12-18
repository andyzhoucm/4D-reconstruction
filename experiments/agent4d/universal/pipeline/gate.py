"""Stage a candidate, screen geometry and independently review rendered results."""

from pathlib import Path
import os, sys, json, shutil, subprocess, time, traceback, hashlib
import concurrent.futures as cf

B = Path.cwd()
U = Path(os.environ["VOLUME"])
read = lambda p: json.loads(Path(p).read_text())


def save(p, x):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, indent=2))
    tmp.replace(p)


def setup(c, tag):
    name = c.name
    p = B / tag / name
    w = p / "work" / name
    for z in [w, p / "logs", p / "reports", p / "assets" / name, p / "videos"]:
        z.mkdir(parents=True, exist_ok=True)
    for q in ["baseline", "code", "raw", "inputs.json"]:
        if not (p / q).exists():
            (p / q).symlink_to(c / q)
    for x in (B / "work").glob("*.so"):
        if not (p / "work" / x.name).exists():
            (p / "work" / x.name).symlink_to(x)
    for f in [
        "input.json",
        "observed.npz",
        "scene.json",
        "atlas.npz",
        "atlas.json",
        "illumination.npz",
        "support.json",
    ]:
        src = c / "baseline" / f
        if src.is_file():
            shutil.copy2(src, w / f)
    for s in [
        "jobs.json",
        "assets/" + name + "/tracks.json",
        "work/" + name + "/audit_route.json",
    ]:
        shutil.copy2(c / s, p / s)
    if (c / "critics").exists():
        for q in (c / "critics").glob("*/answer.json"):
            dst = p / "critics" / q.parent.name
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(q, dst / q.name)
    return p


def run(p, script, *args, gain=1):
    env = dict(os.environ, GAIN=str(gain), VIEW_WORKERS="3")
    with (p / "logs" / "pipeline").open("a") as log:
        print(time.ctime(), script, gain, file=log, flush=True)
        subprocess.run(
            ["timeout", "4200", sys.executable, "-u", str(U / (script + ".py")), *args],
            cwd=p,
            env=env,
            stdout=log,
            stderr=log,
            check=True,
        )


def report(p):
    return read(p / "work" / p.name / "blender.json")["summary"]


def hits(a):
    return a["collision_frames"] + a["substep_collisions"]


def complete(p):
    return (p / "videos" / (p.name + ".mp4")).exists()


def publish(p, stage):
    name = p.name
    w = p / "work" / name
    src = p / "videos" / (name + ".mp4")
    a = report(p)
    note = dict(
        stage=stage,
        source=str(p),
        screen=a["screen"],
        frames=a["frame_count"],
        collisions=hits(a),
    )
    assert src.is_file() and read(w / "verification.json")["frames"] == a["frame_count"]
    for f in sorted(w.glob("review_*.json")):
        z = read(f)
        if z["video_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest():
            note.update(flags=z["flags"], uncertain=z["uncertain"])
    if a["screen"] == "flagged":
        note["topology_alert"] = a.get("topology")
    if hits(a) > 0:
        note["hold"] = "intersection"
    elif "flags" not in note:
        note["hold"] = "missing review"
    else:
        dest = B / "review" / src.name
        if not dest.exists():
            os.link(src, dest)
    save(B / "diagnostics" / (name + ".json"), note)
    print(name, note, flush=True)


def process(c):
    name = c.name
    try:
        tool = read(c / "work" / name / "audit_route.json")["tool"]
        if (B / "diagnostics" / (name[:4] + "_error.json")).exists():
            return
        if complete(c) and hits(report(c)) == 0:
            publish(c, "verified_render")
            return
        if tool == "identity":
            publish(c, "mesh refit")
            from recover_id import recover

            recover(c)
            return
        if tool != "carrier":
            save(
                B / "diagnostics" / (name + ".json"),
                dict(hold="intersections after constrained fit", hits=hits(report(c))),
            )
            return
        gains = [0.16, 0.085, 0.0]
        for tag, gain in enumerate(gains):
            p = setup(c, "pass" + str(tag + 2))
            run(p, "reconcile", gain=gain)
            run(p, "audit_all")
            a = report(p)
            print(name, "gain", gain, "hits", hits(a), flush=True)
            if hits(a):
                continue
            if tool != "transfer":
                try:
                    run(p, "stability")
                except Exception:
                    traceback.print_exc()
            run(p, "studio", name + ".mp4")
            run(p, "visual_gate", "videos", "post")
            publish(p, "constrained_" + str(gain))
            return
        save(
            B / "diagnostics" / (name + ".json"),
            dict(hold="collision after refit", attempts=len(gains)),
        )
    except Exception:
        traceback.print_exc()
        save(
            B / "diagnostics" / (name + ".json"),
            dict(hold="job failure", details=traceback.format_exc()),
        )


if __name__ == "__main__":
    (B / "review").mkdir(exist_ok=True)
    cases = [
        p
        for p in (B / "cases").iterdir()
        if (p / "work" / p.name / "audit_route.json").exists()
        and not (B / "diagnostics" / (p.name + ".json")).exists()
    ]
    modes = sys.argv[1:]
    with cf.ThreadPoolExecutor(2) as ex:
        list(
            ex.map(
                process,
                sorted(
                    [
                        c
                        for c in cases
                        if read(c / "work" / c.name / "audit_route.json")["tool"]
                        in modes
                    ],
                    key=lambda c: modes.index(
                        read(c / "work" / c.name / "audit_route.json")["tool"]
                    ),
                ),
            )
        )
