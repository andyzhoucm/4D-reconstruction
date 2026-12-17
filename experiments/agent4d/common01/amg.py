from pathlib import Path
import torch,sys,numpy as np,json
from PIL import Image
from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
d=Path(sys.argv[1]);job=json.load(open(d/'amg.json'))
model=build_sam2(job['config'],job['checkpoint'],device='cuda',apply_postprocessing=False)
im=np.asarray(Image.open(job['rgb']).convert('RGB'))
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
 proposals=SAM2AutomaticMaskGenerator(model,points_per_side=40,points_per_batch=32,pred_iou_thresh=.72,stability_score_thresh=.85).generate(im)
 tracks=[]
 for x in sorted(proposals,key=lambda v:-v['predicted_iou']):
  m=x['segmentation']
  if not .001<m.mean()<.50 or any((m&b).sum()>.78*(m|b).sum() for b in tracks):continue
  Image.fromarray(m.astype('uint8')*255).save(d/f'm{len(tracks)}.png');tracks.append(m)
  if len(tracks)==36:break
 print(len(tracks))