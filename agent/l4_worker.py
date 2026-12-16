"""Single L4GM segment, using nv-tlabs/L4GM-official core modules, no interpolation."""
import sys
import json
import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from safetensors.torch import load_file
from kiui.cam import orbit_camera

job = json.loads(Path(sys.argv[1]).read_text())
root = Path(job["repo"]).resolve()
os.chdir(root)
sys.path.insert(0,str(root))
from core.models import LGM
from core.options import config_defaults


def observation(frame):
    im = Image.open(frame["rgb"]).convert("RGB")
    mask = np.zeros((im.height,im.width),bool)
    for p in frame["masks"].values():
        mask |= np.array(Image.open(p).convert("L"))>127
    if not mask.any():
        raise ValueError("No visible foreground in frame "+str(frame["id"]))
    alpha = Image.fromarray(mask.astype("uint8")*255)
    fg = Image.composite(im,Image.new("RGB",im.size,"white"),alpha)
    return (ImageOps.pad(fg,(256,256),color="white"),
            np.asarray(ImageOps.pad(alpha,(256,256),color=0))>127)


@torch.no_grad()
def main():
    opt = deepcopy(config_defaults["big"])
    opt.num_frames = 16
    opt.batch_size = 1
    # Official checkpoints exclude LPIPS, which is only used by the training loss.
    opt.lambda_lpips = 0
    net = LGM(opt)
    missing,unexpected = net.load_state_dict(load_file(job["weights"]),strict=False)
    if any(x in dict(net.named_parameters()) for x in missing):
        raise RuntimeError(f"Missing model parameters: {missing[:8]}")
    net = net.eval().half().cuda()
    poses = torch.tensor(np.stack([orbit_camera(0,a,radius=opt.cam_radius,opengl=True)
                                   for a in (0,90,180,270)]),device="cuda",dtype=torch.float32)
    poses[:,:3,1:3] *= -1
    view = torch.linalg.inv(poses).transpose(1,2)
    proj = view @ net.gs.proj_matrix.to(view)
    def render(g):
        result = net.gs.render(g[None].float(),view[None],proj[None],-poses[None,:,:3,3])
        return tuple(F.interpolate(result[key][0],(256,256),mode="bilinear",align_corners=False)
                     for key in ("image","alpha"))

    def pil(x):
        return Image.fromarray((x.permute(1,2,0).clamp(0,1)*255).byte().cpu().numpy())

    out = Path(job["folder"])
    init = torch.as_tensor(np.load(job["asset"]),device="cuda",dtype=torch.float32)
    multi,_ = render(init)
    pil(torch.cat(list(multi),dim=2)).save(out/"anchor_views.jpg")
    obs = [observation(f) for f in job["frames"]]
    sequence = multi[None].repeat(opt.num_frames,1,1,1,1)
    for j in range(opt.num_frames):
        im = obs[min(j,len(obs)-1)][0]
        sequence[j,0] = torch.tensor(np.array(im),device="cuda").permute(2,0,1)/255.
    x = sequence.flatten(0,1)
    x = (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
    rays = net.prepare_default_rays("cuda").repeat(opt.num_frames,1,1,1)
    with torch.autocast("cuda",dtype=torch.float16):
        g = net.forward_gaussians(torch.cat([x,rays],1)[None]).float()
    rows = []
    for j,frame in enumerate(job["frames"][1:],1):
        i = frame["id"]
        if not torch.isfinite(g[j]).all():
            raise ValueError("Invalid 4D output")
        img,alpha = render(g[j])
        real,m = obs[j]
        pred = alpha[0,0].cpu().numpy()>.5
        iou = float((pred&m).sum()/max(1,(pred|m).sum()))
        cmp = Image.new("RGB",(512,256))
        cmp.paste(real)
        cmp.paste(pil(img[0]),(256,0))
        path = out/f"{i}.jpg"
        cmp.save(path)
        asset = out/f"{i}.npy"
        np.save(asset,g[j].cpu().numpy())
        rows.append(dict(id=i,iou=iou,comparison=str(path),asset=str(asset)))
    (out/"result.json").write_text(json.dumps({"frames":rows}))


main()
