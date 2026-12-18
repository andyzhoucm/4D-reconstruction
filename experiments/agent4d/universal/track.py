"""Propagate automatically selected RGB masks in both directions."""

import sys, json, torch, numpy as np
from pathlib import Path
from PIL import Image
from sam2.build_sam import build_sam2_video_predictor

job = json.load(open(sys.argv[1]))
root = Path(job["out"])
video = root / "jpeg"
video.mkdir()
for j, row in enumerate(job["frames"]):
    im = Image.open(row["rgb"]).convert("RGB")
    im.save(video / f"{j:06}.jpg", quality=97)
W, H = im.size
model = build_sam2_video_predictor(job["config"], job["checkpoint"], device="cuda")
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    state = model.init_state(video_path=str(video))
    for g, group in enumerate(job["groups"]):
        seed = group["seed"]
        for rev in (False, True):
            if rev and seed == 0:
                continue
            model.reset_state(state)
            for j, box in enumerate(group["boxes"]):
                model.add_new_mask(
                    inference_state=state,
                    frame_idx=seed,
                    obj_id=j + 1,
                    mask=np.asarray(Image.open(box)) > 127,
                )
            for i, ids, masks in model.propagate_in_video(
                state, start_frame_idx=seed, reverse=rev
            ):
                assert torch.isfinite(masks).all()
                np.save(
                    root / f"group{g}_{i}.npy",
                    masks[:, 0].clamp(-16, 16).cpu().float().numpy().astype("f2"),
                )
