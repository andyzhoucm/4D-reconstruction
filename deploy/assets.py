"""Pinned downloads. Default mode only verifies local files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(os.environ.get("AGENT4D_DATA", "~/agent4d_data")).expanduser().resolve()
SOURCES = {
    "sam3d": "facebook/sam-3d-objects/resolve/2e73555018d2741ccd486e56c24fac41155a1dc6",
    "sam2": "facebook/sam2.1-hiera-large/resolve/665f8e2ad61cf5f53d65644ff27c8ee525124610",
    "l4gm": "jiawei011/L4GM/resolve/9e771eef1b58ffbf9c7d415ba4326647ba6c09ce",
}
MOGE = "ad326bfb61facd6c52b5a825bc1e34d7c97d9672"
HUB = ROOT / "cache/huggingface/hub/models--Ruicheng--moge-vitl"
BLENDER = "blender-4.5.18-linux-x64"
DINO = "dinov2_vitl14_reg4_pretrain.pth"


def assets():
    table = json.loads(Path(__file__).with_name("checkpoints.json").read_text())
    for name, digest in table.items():
        group, remote = name.split("/", 1)
        yield group, ROOT/"checkpoints"/name, digest, "https://huggingface.co/"+SOURCES[group]+"/"+remote
    yield ("moge", HUB/"snapshots"/MOGE/"model.pt",
           "da96b09a0485a3c45a5aa455e67743c8b4efc4dd8437c1f2aa93c2b4303d957f",
           f"https://huggingface.co/Ruicheng/moge-vitl/resolve/{MOGE}/model.pt")
    yield ("dino", ROOT/"cache/torch/hub/checkpoints"/DINO,
           "36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51",
           "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/"+DINO)
    yield ("blender", ROOT/"blender"/(BLENDER+".tar.xz"),
           "1109ac2261edee8d1074283ddefc6f150a7590e1d6c73ac00144ce64cc81ffad",
           "https://download.blender.org/release/Blender4.5/"+BLENDER+".tar.xz")


def valid(path, digest):
    if not path.is_file():
        return False
    # Hugging Face uses Git blob IDs for small, non-LFS files.
    h = hashlib.sha256() if len(digest) == 64 else hashlib.sha1(
        f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == digest


def fetch(group, path, digest, url):
    import requests
    if path.exists():
        raise ValueError("existing file failed checksum, inspect before replacing")
    headers = {"Accept-Encoding": "identity"}
    if group == "sam3d":
        if not os.getenv("HF_TOKEN"):
            raise ValueError("HF_TOKEN missing")
        headers["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+".part")
    if valid(tmp, digest):
        tmp.replace(path)
        return
    for attempt in range(6):
        offset = tmp.stat().st_size if tmp.exists() else 0
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(15, 60)) as response:
                code = response.status_code
                if code in (401, 403, 404, 416):
                    raise ValueError(f"HTTP {code}")
                response.raise_for_status()
                if code == 206 and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError("unexpected byte range")
                with tmp.open("ab" if code == 206 else "wb") as out:
                    for chunk in response.iter_content(1 << 20):
                        out.write(chunk)
            if not valid(tmp, digest):
                raise ValueError("checksum mismatch in .part")
            tmp.replace(path)
            return
        except requests.RequestException as exc:
            # Never log signed redirect URLs or authorization headers.
            if attempt == 5:
                raise ValueError(type(exc).__name__) from None
            time.sleep(min(2**attempt, 12))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--group", choices=[*SOURCES, "dino", "moge", "blender"])
    parser.add_argument("--manual-generators", action="store_true")
    args = parser.parse_args()
    errors = 0
    denied = set()
    for group, path, digest, url in assets():
        if args.group and group != args.group:
            continue
        try:
            if not valid(path, digest):
                if not args.fetch or group in denied:
                    raise ValueError("missing or invalid")
                if args.manual_generators and path.name in ("slat_generator.ckpt", "ss_generator.ckpt"):
                    raise ValueError("awaiting manual upload")
                fetch(group, path, digest, url)
            if group == "moge":
                ref = HUB/"refs/main"
                if args.fetch:
                    ref.parent.mkdir(parents=True, exist_ok=True)
                    ref.write_text(MOGE)
                if not ref.exists() or ref.read_text().strip() != MOGE:
                    raise ValueError("MoGe cache reference missing or incorrect")
            print("OK", path, flush=True)
        except (OSError, ValueError) as exc:
            if str(exc) in ("HTTP 401", "HTTP 403"):
                denied.add(group)
            print("FAIL", path, exc, flush=True)
            errors += 1
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
