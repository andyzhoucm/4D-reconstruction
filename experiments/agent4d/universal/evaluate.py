"""Read-only scoring of finished predictions, with incomplete memory masks."""
import sys,cv2,json,numpy as np
from pathlib import Path
from multiprocessing import Pool
d,ref=map(lambda x:Path(x).resolve(),sys.argv[1:3])
assert (d/'verification.json').exists()
sys.path.insert(0,str(d/'runtime'))
from surfaces import clean,dominant_region,tracked,mesh,draw
cv2.setNumThreads(1)
load=lambda key:json.loads((d/(key+'.json')).read_text())
rows=load('tracks');meta=load('input_hashes');metrics=load('metrics')
folders=sorted(p for p in ref.iterdir() if p.is_dir())
assert folders
def score(i):
 r=rows[i];info=meta[i];src=cv2.imread(r['rgb'])
 truth=np.zeros(src.shape[:2],bool)
 for folder in folders:
  img=cv2.imread(str(folder/f'{i:06}.png'),-1)
  w,h=info['size'];assert img.shape==(h,w,4),img.shape
  y,x=info['pad'];s=info['scale'];W,H=round(w*s),round(h*s)
  truth[y:y+H,x:x+W]|=cv2.resize(img[:,:,3],(W,H),interpolation=cv2.INTER_NEAREST)>0
 m=clean(dominant_region(src,tracked(r)))
 z=np.load(d/'depth'/(Path(r['rgb']).stem+'.npy'))
 depth=np.clip(cv2.GaussianBlur(z,(7,7),2)/np.median(z[m])-1,-.08,.08)*640 if m.any() else z
 base=draw([mesh(m,depth,src)],(0,0),(640,480),center=[320,240,0],scale=1)[1]>0
 with np.load(d/'maps'/f'{i:04}.npz') as a:
  pred=a['front_ids']>0
  return [i,truth.sum(),(base&truth).sum(),(pred&truth).sum(),pred.sum(),base.sum(),(a['raw'].any(0)&truth).sum(),a['holes'].sum()]
with Pool(6) as pool:table=np.array(pool.map(score,range(len(rows))))
ix=table[:,1]>0
total=table.sum(0)
report=dict(frames=len(rows),annotated=int(ix.sum()),empty=int((table[:,4]==0).sum()),holes=int(total[7]),foreground=float(table[:,4].mean()/307200),baseline_foreground=float(table[:,5].mean()/307200),mean_flow_iou=float(np.mean([x for r in metrics for x in r['temporal_iou']])))
if ix.any():
 q=table[ix];rec=q[:,3]/q[:,1]
 report.update(baseline=total[2]/total[1],projection=total[3]/total[1],raw=total[6]/total[1],worst_frame=int(q[rec.argmin(),0]),minimum=float(rec.min()),complete_misses=int((rec==0).sum()),below_half=int((rec<.5).sum()))
print(json.dumps(report))
(d/'memory_eval.json').write_text(json.dumps(dict(summary=report,columns='frame gt base_hit hit visible base_visible raw_hit holes'.split(),rows=table.tolist())))
