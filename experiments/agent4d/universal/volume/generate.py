"""SAM 3D Objects environment. Return local mesh, splats and camera-space correspondences."""

import sys
import os
import json
from pathlib import Path
import numpy as np
from PIL import Image

job = json.loads(Path(sys.argv[1]).read_text())
root = Path(job["repo"]).resolve()
os.chdir(root)
sys.path[:0] = [str(root / "notebook"), str(root)]
import torch

# Torch Hub tries to resolve the default branch online even for cached weights.
# Use the provisioned local repository for this process only.
_cached_dino = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
_load = torch.hub.load


def cached_load(repo_or_dir, model, *args, **kw):
    if (
        str(repo_or_dir) == "facebookresearch/dinov2"
        and (_cached_dino / "hubconf.py").exists()
    ):
        repo_or_dir = str(_cached_dino)
        kw["source"] = "local"
    return _load(repo_or_dir, model, *args, **kw)


torch.hub.load = cached_load
from inference import (
    Inference,
    make_scene,
    ready_gaussian_for_video_rendering,
    render_video,
)


def array(x):
    return x.detach().float().cpu().numpy()


def run():
    model = Inference(job["pipeline"], compile=False)
    for spec in job["items"]:
        if Path(spec["path"]).is_file():
            continue
        im = np.array(Image.open(spec["rgb"]).convert("RGB"))
        m = np.array(Image.open(spec["mask"]).convert("L")) > 127
        pred = model(im, m, seed=spec["seed"])
        gs = pred["gs"]
        mesh = pred["mesh"][0]
        xyz = array(gs.get_xyz)
        # Use the same camera mapping for the mesh and Gaussian, fitted in parent process.
        scene = make_scene(pred)
        camera = array(scene.get_xyz) * np.array([-1.0, -1.0, 1.0], np.float32)
        color = np.clip(
            0.5 + 0.28209479177 * array(gs._features_dc).reshape(len(xyz), -1, 3)[:, 0],
            0,
            1,
        )
        g = np.column_stack(
            (
                xyz,
                array(gs.get_opacity),
                array(gs.get_scaling),
                array(gs.get_rotation),
                color,
            )
        )
        path = Path(spec["path"])
        np.savez(
            str(path) + ".partial.npz",
            v=array(mesh.vertices),
            f=array(mesh.faces).astype(np.int32),
            g=g,
            camera=camera,
        )
        os.replace(str(path) + ".partial.npz", path)
        print("MESH", path, len(mesh.vertices), len(mesh.faces), flush=True)
        del im, m, pred, gs, mesh, scene, xyz, camera, g


with torch.no_grad():
    run()
