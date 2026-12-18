from common import *
from concurrent.futures import ThreadPoolExecutor


def audit(name):
    d, t, out, n = inputs(name)
    if not (out / "scene.json").exists():
        print("missing", name)
        return
    if (out / "blender.json").exists():
        return
    with open(Path("logs") / (name + ".blender"), "w") as log:
        rc = __import__("subprocess").call(
            [
                os.environ["BLENDER_BIN"],
                "-b",
                "--factory-startup",
                "-t",
                "1",
                "--python-exit-code",
                "1",
                "-P",
                str(Path(__file__).with_name("blender_check.py").resolve()),
                "--",
                str(out.resolve()),
            ],
            stdout=log,
            stderr=log,
        )
    print(name, rc, flush=True)


with ThreadPoolExecutor(6) as pool:
    list(pool.map(audit, sys.argv[1:] or read("jobs.json")))
