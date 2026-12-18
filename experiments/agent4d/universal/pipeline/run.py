"""Agent4D full-sequence reconstruction, cached refit and offline verification."""

import argparse
import concurrent.futures as futures
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
VOLUME = HERE.parent / "volume"


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def save(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def key(s):
    if not isinstance(s, str) or not re.fullmatch("[0-9]{4}", s):
        raise ValueError(f"Expected four-digit grouping key, got {s!r}")
    return s


def validate(manifest):
    """Require independently supplied total; a consecutive prefix alone is insufficient."""
    jobs = read(manifest)
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("Non-empty manifest required")
    ids = set()
    for job in jobs:
        i = key(job["id"])
        if i in ids:
            raise ValueError(f"Duplicate key {i}")
        ids.add(i)
        targets = job["targets"]
        if (
            not isinstance(targets, list)
            or not targets
            or not all(
                isinstance(s, str) and s.strip() for s in [job["scene"], *targets]
            )
            or len(set(targets)) != len(targets)
        ):
            raise ValueError(f"{i}: supply a scene and distinct, nonempty targets")
        path = (manifest.parent / job["frames"]).resolve(strict=True)
        files = [
            p for p in path.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        ]
        count = job["count"]
        if (
            type(count) != int
            or count < 3
            or len(files) != count
            or not all(
                p.is_file() and p.stem.isascii() and p.stem.isdigit() for p in files
            )
            or sorted(int(p.stem) for p in files) != list(range(count))
        ):
            raise ValueError(
                f"{i}: expected exactly {count} numbered frames starting at 0"
            )
        job["frames"] = str(path)
    return jobs


def configure():
    env = os.environ
    env["AGENT4D_PYTHON"] = sys.executable
    home = Path(env.setdefault("ENVS", str(Path(sys.executable).parents[2]))).resolve()
    env["ENVS"] = str(home)
    data = Path(env.setdefault("AGENT4D_DATA", "/root/agent4d_data")).resolve()
    env["AGENT4D_DATA"] = str(data)
    env.setdefault("AGENT_MODEL", "qwen4-max")
    env.setdefault(
        "BLENDER_BIN", str(data / "blender/blender-4.5.18-linux-x64/blender")
    )
    env.setdefault("SAM3D_PYTHON", str(home / "sam3d-objects/bin/python"))
    env.setdefault("TORCH_HOME", str(data / "cache/torch"))
    env.setdefault("HF_HOME", str(data / "cache/huggingface"))
    env.setdefault("AGENT4D_CONFIG", str(ROOT / "runs/server.json"))
    env["AGENT4D_CONFIG"] = str(Path(env["AGENT4D_CONFIG"]).resolve())
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        EXTRA_RENDERER="1",
    )


def workspace(parent, prefix):
    parent.mkdir(exist_ok=True, parents=True)
    dest = Path(tempfile.mkdtemp(dir=parent.resolve(), prefix=prefix + "_"))
    print(dest, flush=True)
    for name in ("cases", "logs", "raw", "diagnostics", "work", "videos", "review"):
        (dest / name).mkdir()
    for src in (HERE.parent, HERE.parent.parent / "common01", ROOT / "agent"):
        shutil.copytree(
            src,
            dest / "code" / src.relative_to(ROOT),
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".env", "*.so"),
        )
    for p in HERE.iterdir():
        if p.suffix in {".sh", ".py"} and p.name != "run.py":
            shutil.copy2(p, dest / p.name)
    # One cooperative GPU lock across batches. Never hold the CPU render queue on it.
    lock = Path(
        os.environ.get("AGENT4D_GPU_LOCK", str(parent / ".agent4d-gpu.lock"))
    ).resolve()
    lock.touch(exist_ok=True)
    (dest / "sam.lock").symlink_to(lock)
    rev = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    save(
        dest / "build.json",
        dict(revision=rev.stdout.strip(), python=sys.version, entry=str(HERE)),
    )
    for src, name in [
        (HERE.parent.parent / "common01/r.cpp", "r"),
        (VOLUME / "solid.cpp", "solid"),
        (VOLUME / "texture.cpp", "texture"),
    ]:
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(src),
                "-o",
                str(dest / "work" / (name + ".so")),
            ],
            check=True,
        )
    return dest


def run(cmd, cwd, log):
    with log.open("a") as out:
        subprocess.run(
            ["timeout", "10800", *map(str, cmd)],
            cwd=cwd,
            stdout=out,
            stderr=subprocess.STDOUT,
            check=True,
        )


def case_dir(root, name):
    c = root / "cases" / name
    for sub in ["assets", "logs", "reports", "work/" + name]:
        (c / sub).mkdir(parents=True)
    for link in ["raw", "code", "inputs.json", "sam.lock", "videos"]:
        (c / link).symlink_to(root / link)
    for library in (root / "work").glob("*.so"):
        (c / "work" / library.name).symlink_to(library)
    return c


def fresh(root, item):
    i = item["id"]
    name = i + "_scene"
    c = case_dir(root, name)
    d = root / "raw" / i
    d.mkdir()
    (d / "rgb").symlink_to(item["frames"])
    count = item["count"]
    save(
        d / "full.ready",
        dict(
            id=i,
            name=name,
            kind="full",
            start=0,
            last=count - 1,
            total=count,
            count=count,
            source=item["frames"],
        ),
    )
    features = root / "code" / VOLUME.parent.relative_to(ROOT) / "features.sh"
    run(
        ["flock", root / "sam.lock", "bash", features, d / "rgb", d / "trial"],
        root,
        c / "logs/features",
    )
    for stage in ("generate", "fit", "render", "review"):
        run(["bash", "../../case.sh", stage], c, c / "logs" / stage)
    w = c / "work" / name
    result = read(w / "verification.json")
    review = read(w / "review_current.json")
    if (
        result["frames"] != count
        or digest(root / "videos" / (name + ".mp4")) != review["video_sha256"]
    ):
        raise ValueError("Output does not match the verified source or review")
    save(
        root / "diagnostics" / (name + ".json"),
        dict(
            name=name,
            frames=count,
            review=review,
            checks=read(w / "checks.json") if (w / "checks.json").is_file() else None,
            physics=result["physics"]["screen"],
        ),
    )


def base_case(base, i):
    (case,) = (base / "cases").glob(key(i) + "_*")
    if not re.fullmatch("[0-9]{4}_[A-Za-z0-9_.-]+", case.name):
        raise ValueError(case.name)
    v = read(base / "raw" / i / "full.ready")
    w = case / "work" / case.name
    if not (
        v["kind"] == "full"
        and v["start"] == 0
        and v["last"] + 1
        == v["total"]
        == v["count"]
        == read(w / "verification.json")["frames"]
        and (w / "movie.mp4").is_file()
    ):
        raise ValueError(f"Incomplete base case {case.name}")
    return case


def refit(root, i):
    (c,) = (root / "cases").glob(i + "_*")
    for src in [root / "base" / "cases" / c.name]:
        for q in src.glob("critics/*/answer.json"):
            dst = c / "critics" / q.parent.name
            dst.mkdir(exist_ok=True, parents=True)
            shutil.copy2(q, dst / q.name)
    run(["bash", "../../refit.sh"], c, c / "logs/refit")


def verify(directory, manifest):
    rows = read(manifest)
    expected = {r["file"] for r in rows}
    if (
        not rows
        or len(rows) != len(expected)
        or expected != {p.name for p in directory.glob("*.mp4")}
    ):
        raise ValueError("Movie inventory mismatch")
    for row in rows:
        p = directory / row["file"]
        if digest(p) != row["sha256"]:
            raise ValueError(f"Hash mismatch: {p.name}")
        info = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-count_packets",
                    "-show_entries",
                    "stream=nb_read_packets,width,height,avg_frame_rate",
                    "-of",
                    "json",
                    p,
                ]
            )
        )["streams"][0]
        if (
            int(info["nb_read_packets"]),
            info["width"],
            info["height"],
            info["avg_frame_rate"],
        ) != (row["frames"], 1920, 1440, "12/1"):
            raise ValueError(f"Unexpected video stream: {p.name}")
    print(f"Verified {len(rows)} review selections")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="action", required=True)
    for command in ["check", "run", "refit", "verify"]:
        p = sub.add_parser(command)
        p.add_argument("source", type=Path)
        if command == "refit":
            p.add_argument("ids", nargs="+", type=key)
        if command in ["run", "refit"]:
            p.add_argument("--workers", type=int, choices=range(1, 9), default=2)
            p.add_argument(
                "--parent",
                type=Path,
                default=Path("/root/agent4d_results/03_scene_composition/take04"),
            )
    args = ap.parse_args()
    src = args.source.resolve()
    if args.action == "verify":
        return verify(src, ROOT / "docs/accepted.json")
    if args.action in ["run", "check"]:
        jobs = validate(src)
        if args.action == "check":
            print(f"{len(jobs)} complete sequences")
            return
        items = {j["id"]: j for j in jobs}
    else:
        items = {i: i for i in args.ids}
        for i in items:
            base_case(src, i)
    configure()
    root = workspace(args.parent, args.action)
    vol = root / "code" / VOLUME.relative_to(ROOT)
    os.environ.update(
        VOLUME=str(vol),
        PYTHONPATH=os.pathsep.join(map(str, [root / "code", vol, vol.parent])),
    )
    (root / "list").write_text("\n".join(items) + "\n")
    if args.action == "run":
        save(
            root / "inputs.json",
            {i: [j["scene"], *j["targets"]] for i, j in items.items()},
        )
        save(root / "manifest.json", jobs)
    else:
        (root / "base").symlink_to(src)
        shutil.copy2(src / "inputs.json", root / "inputs.json")
        run([sys.executable, "prep.py"], root, root / "logs/prep")

    def one(i):
        try:
            (fresh if args.action == "run" else refit)(root, items[i])
            print(i, "processed", flush=True)
        except Exception:
            save(
                root / "diagnostics" / (i + "_error.json"),
                dict(hold="failed", trace=traceback.format_exc()),
            )
            print(i, "failed", file=sys.stderr, flush=True)

    with futures.ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(one, items))
    if args.action == "refit":
        run(
            [
                sys.executable,
                "gate.py",
                "contact",
                "hinge",
                "cover",
                "carrier",
                "piston",
                "transfer",
                "free",
                "identity",
            ],
            root,
            root / "logs/gate",
        )
    target = root / ("review" if args.action == "refit" else "videos")
    print(target)
    if any(
        (root / "diagnostics" / (i + "_error.json")).exists()
        or not list(target.glob(i + "_*.mp4"))
        for i in items
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
