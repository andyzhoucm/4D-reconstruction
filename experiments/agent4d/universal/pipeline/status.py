from pathlib import Path
import json, hashlib, re, ast

base = Path(__file__).resolve().parent


def summary():
    for i in (base / "list").read_text().split():
        f = next((base / "diagnostics").glob(i + "*.json"), None)
        if not f:
            print(i, "pending")
            continue
        r = json.loads(f.read_text())
        m = base / "review" / (f.stem + ".mp4")
        if not m.exists():
            print(i, "refit or held", r.get("hold", ""))
            continue
        p = Path(r["source"])
        w = p / "work" / p.name
        v = json.loads((w / "verification.json").read_text())
        b = json.loads((w / "blender.json").read_text())["summary"]
        assert (
            b["frame_count"]
            == v["frames"]
            == json.loads((base / "base/raw" / i / "full.ready").read_text())["total"]
        )
        assert not b["collision_frames"] and not b["substep_collisions"]
        assert [a["sha256"] for a in b["topology"]] == v["object_files_sha256"]
        assert len(v["views"]) == 8
        flags = list(r.get("flags", []))
        for log in [p / "logs/redo", p / "logs/pipeline"]:
            if log.exists():
                for row in re.findall(
                    "'issues': (\\[[^\\]]*\\])", log.read_text(errors="replace")
                ):
                    flags += ast.literal_eval(row)
        print(i, v["frames"], b["screen"], ", ".join(flags) or "no flags")


if __name__ == "__main__":
    summary()
