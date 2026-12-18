import route_tracks as r
from pathlib import Path
import sys

name = sys.argv[1]
d = Path("raw", name[:4], "trial").resolve()
p = d / "bank_routes.json"
if p.exists():
    p.replace(d / "bank_first.json")


def exhaustive(d, rows):
    keys = list(rows[0]["masks"])

    def apply(i):
        row = rows[i]
        return dict(
            rgb=row["rgb"], masks={str(j): row["masks"][k] for j, k in enumerate(keys)}
        )

    return [(k, None, 0) for k in keys], apply


r.bank = exhaustive
r.prepare(name)
