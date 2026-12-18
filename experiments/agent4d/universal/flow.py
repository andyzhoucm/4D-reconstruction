from pathlib import Path
import torch, json, numpy as np
from PIL import Image
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights

torch.set_num_threads(2)
net = raft_small(weights=Raft_Small_Weights.DEFAULT).cuda().eval()


@torch.inference_mode()
def do(k, box):
    d = Path(k)
    rows = json.load(open(d / "tracks.json"))
    folder = d / "flow"
    folder.mkdir(exist_ok=True)

    def load(i):
        return torch.as_tensor(
            np.array(Image.open(rows[i]["rgb"]).convert("RGB").crop(box))
        ).permute(2, 0, 1)

    for i in range(0, len(rows) - 1, 6):
        batch = (
            torch.stack([load(t) for t in range(i, min(i + 7, len(rows)))])
            .cuda()
            .float()
            / 127.5
            - 1
        )
        x, y = batch[:-1], batch[1:]
        n = len(x)
        z = (
            net(torch.cat([x, y]), torch.cat([y, x]), num_flow_updates=12)[-1]
            .permute(0, 2, 3, 1)
            .cpu()
            .numpy()
        )
        for j in range(n):
            np.save(folder / f"{i + j:04}.npy", np.stack([z[j], z[n + j]]).astype("f2"))
        if i % 60 == 0:
            print(k, i, flush=True)
    (folder / "box.json").write_text(json.dumps(box))


import sys

do(sys.argv[1], (0, 0, 640, 480))
