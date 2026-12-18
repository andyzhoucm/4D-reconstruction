from sequence_fit import *
from concurrent.futures import ThreadPoolExecutor
import subprocess

name = next(iter(read("jobs.json")))
d, t, o, n = inputs(name)
modes = read(o / "motion.json")


def run(k):
    if (o / f"candidate{k}.npz").exists() and (o / f"candidate{k}.json").exists():
        return
    if (o / f"object{k}.npz").exists() and modes[k]["tool"] != "panel":
        return
    subprocess.run(
        [
            sys.executable,
            "-u",
            str(Path(__file__).with_name("sequence_fit.py")),
            name,
            str(k),
        ],
        check=True,
    )


with ThreadPoolExecutor(4) as pool:
    list(pool.map(run, range(len(t))))
Path("fitted").touch()
