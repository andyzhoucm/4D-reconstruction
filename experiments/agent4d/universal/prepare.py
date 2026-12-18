"""Ingest a numbered image sequence, keeping originals separate from network input."""

import json, cv2, sys, hashlib, re
from pathlib import Path

src, d = map(lambda p: Path(p).resolve(), sys.argv[1:3])
files = sorted(
    (p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")),
    key=lambda p: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", p.name)],
)
assert len(files) >= 3
d.mkdir(parents=True, exist_ok=False)
(d / "frames").mkdir()
rows = []
manifest = []
for i, p in enumerate(files):
    im = cv2.imread(str(p))
    h, w = im.shape[:2]
    scale = min(640 / w, 480 / h)
    W, H = round(w * scale), round(h * scale)
    pad = ((480 - H) // 2, (640 - W) // 2)
    image = cv2.copyMakeBorder(
        cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA),
        pad[0],
        480 - H - pad[0],
        pad[1],
        640 - W - pad[1],
        cv2.BORDER_REPLICATE,
    )
    out = d / "frames" / f"{i:06}.png"
    assert cv2.imwrite(str(out), image)
    rows.append(dict(id=i, rgb=str(out)))
    manifest.append(
        dict(
            frame=i,
            source=p.name,
            sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            size=[w, h],
            scale=scale,
            pad=pad,
        )
    )
(d / "tracks.json").write_text(json.dumps(rows))
(d / "input_hashes.json").write_text(json.dumps(manifest))
(d / "STATUS").write_text("diagnostic")
