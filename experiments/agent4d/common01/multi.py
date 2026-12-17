"""SAM2 adapter. The seed frame, identities and boxes come from the policy."""
import sys,json,torch,numpy as np
from pathlib import Path
from PIL import Image
from sam2.build_sam import build_sam2_video_predictor
job=json.load(open(sys.argv[1]))
root=Path(job['out'])
video=root/'jpeg'
video.mkdir()
for j,row in enumerate(job['frames']):
    im=Image.open(row['rgb']).convert('RGB')
    im.save(video/f'{j:06}.jpg',quality=97)
W,H=im.size
model=build_sam2_video_predictor(job['config'],job['checkpoint'],device='cuda')
seed=job['seed']
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
    for rev in (False,True):
        state=model.init_state(video_path=str(video))
        for k in job["refs"]:
            model.add_new_mask(inference_state=state,frame_idx=k,obj_id=1,mask=np.asarray(Image.open(root/f"anchor{k}.png"))>127)
        for i,ids,masks in model.propagate_in_video(state,start_frame_idx=(len(job["frames"])-1 if rev else 0),reverse=rev):
            for oid,m in zip(ids,masks):
                assert torch.isfinite(m).all()
                Image.fromarray((m[0].cpu().numpy()>0).astype('uint8')*255).save(root/f'{i}_{int(rev)}.png')
