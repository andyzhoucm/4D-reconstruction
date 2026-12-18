import os
import numpy as np, torch, sys, cv2
from pathlib import Path
from moge.model.v1 import MoGeModel

R = Path(sys.argv[1])
out = R / "depth"
out.mkdir(exist_ok=True)
model = (
    MoGeModel.from_pretrained(
        str(
            next(
                (
                    Path(os.environ["HF_HOME"])
                    / "hub/models--Ruicheng--moge-vitl/snapshots"
                ).glob("*/model.pt")
            )
        )
    )
    .cuda()
    .eval()
)
import json

files = [Path(r["rgb"]) for r in json.load(open(R / "tracks.json"))]
with torch.inference_mode():
    for j in range(0, len(files), 4):
        batch = files[j : j + 4]
        images = np.stack([cv2.imread(str(p))[:, :, ::-1] for p in batch])
        x = torch.from_numpy(images).cuda().permute(0, 3, 1, 2).float() / 255.0
        d = (
            model.infer(x, fov_x=49.1, resolution_level=7, apply_mask=False)["depth"]
            .cpu()
            .numpy()
        )
        for p, z in zip(batch, d):
            np.save(out / (p.stem + ".npy"), z)
        if not j % 40:
            print(j, flush=True)
