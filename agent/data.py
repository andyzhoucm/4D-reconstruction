import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageDraw


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False),
                          encoding="utf8")


def rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def mask(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L")) > 127


def tile(imgs, side=240):
    out = Image.new("RGB", (side*len(imgs), side), "white")
    for i, im in enumerate(imgs):
        out.paste(ImageOps.pad(im.convert("RGB"), (side, side), color="white"), (i*side, 0))
    return out


def inspect(frame, name):
    im = rgb(frame["rgb"])
    m = Image.fromarray(mask(frame["masks"][name]))
    box = m.getbbox()
    if box is None:
        raise ValueError(f"No target pixels for {name} at {frame['id']}")
    return tile([im, Image.composite(im, Image.new("RGB", im.size, "white"), m).crop(box)])


def prepare(video, masks, output):
    import cv2
    cap = cv2.VideoCapture(str(video))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    tracks = sorted(x for x in Path(masks).iterdir() if x.is_dir() and not x.name.startswith("."))
    if not tracks:
        raise ValueError("No track directories")
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i = len(frames)
        path = output/f"{i:06}.png"
        Image.fromarray(frame[..., ::-1]).save(path)
        paths = {t.name:str((t/path.name).resolve()) for t in tracks if (t/path.name).is_file()}
        frames.append(dict(id=i, rgb=str(path.resolve()), masks=paths))
    cap.release()
    if not frames:
        raise ValueError("Cannot decode video")
    write(output/"frames.json", frames)


def demo(root):
    # Synthetic observations and tool responses exercise the same policy and state machine.
    frames = []
    for i in range(9):
        im = Image.new("RGB", (180, 120), "white")
        paths = {}
        for n, x, color in [("blue", 12, "navy"), ("red", 78+i*3, "tomato")]:
            m = Image.new("L", im.size)
            w = 26 if i in (0,4) else 46
            box = [x, 35, x+w, 90]
            ImageDraw.Draw(im).rectangle(box, fill=color)
            ImageDraw.Draw(m).rectangle(box, fill=255)
            p = root/f"{i}_{n}.png"
            m.save(p)
            paths[n] = str(p)
        p = root/f"{i}.png"
        im.save(p)
        frames.append(dict(id=i, rgb=str(p), masks=paths))
    write(root/"frames.json", frames)
    return frames
