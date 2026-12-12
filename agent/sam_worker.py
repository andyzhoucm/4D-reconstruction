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
sys.path[:0] = [str(root/"notebook"),str(root)]
import torch
from inference import Inference, make_scene, ready_gaussian_for_video_rendering, render_video


def array(x):
    return x.detach().float().cpu().numpy()


def run():
    model = Inference(job["pipeline"], compile=False)
    for spec in job["items"]:
        im = np.array(Image.open(spec["rgb"]).convert("RGB"))
        m = np.array(Image.open(spec["mask"]).convert("L"))>127
        pred = model(im,m,seed=spec["seed"])
        gs = pred["gs"]
        mesh = pred["mesh"][0]
        xyz = array(gs.get_xyz)
        # Use the same camera mapping for the mesh and Gaussian, fitted in parent process.
        scene = make_scene(pred)
        camera = array(scene.get_xyz)*np.array([-1.,-1.,1.],np.float32)
        color = np.clip(.5+.28209479177*array(gs._features_dc).reshape(len(xyz),-1,3)[:,0],0,1)
        g = np.column_stack((xyz,array(gs.get_opacity),array(gs.get_scaling),
                             array(gs.get_rotation),color))
        path = Path(spec["path"])
        np.savez(path,v=array(mesh.vertices),f=array(mesh.faces).astype(np.int32),g=g,camera=camera)
        gs.save_ply(str(path.with_suffix(".ply")))
        scene = ready_gaussian_for_video_rendering(scene)
        views = render_video(scene,resolution=240,num_frames=5,bg_color=(1,1,1))["color"]
        strip = np.concatenate([np.asarray(x) for x in views[:4]],axis=1)
        if strip.dtype != np.uint8:
            strip = (strip.clip(0,1)*255).astype(np.uint8)
        Image.fromarray(strip).convert("RGB").save(path.with_suffix(".jpg"))


with torch.no_grad():
    run()
