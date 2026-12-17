from memorymovie import *
from PIL import Image
D=W/'memory01';O=W/'pose01';samples=Path('/root/agent4d_data/datasets')
if __name__=='__main__':
 rows=read(L/'all0032/tracks.json');n=len(rows);a=[]
 for i,r in enumerate(rows):
  p=D/'recall'/str(int(i>n//2))/f'{min(i,n-1-i)}_1.png'
  m=mask(p)
  a.append([i,int(m.sum()/9),*np.round(bbox(m)/3,1).tolist()])
 write(R/'vis.json',a);print([x for x in a if 26<=x[0]<=38 or 154<=x[0]<=171])
 for where in ['samples','extra_samples']:
  for folder in sorted((samples/where/'with_gt_memory/input').glob('*')):
   if where=='extra_samples' and not (folder/'source.json').exists():continue
   files=sorted(folder.glob('*.png'));groups=sorted((samples/where/'with_gt_memory_mask/input'/folder.name).glob('*'))
   imgs=[]
   for p in files[::max(1,len(files)//4)][:4]:
    im=np.array(rgb(p));imgs.append((p.stem,Image.fromarray(im)))
    for d in groups:
     m=np.array(rgb(d/p.name)).max(-1)>0
     imgs.append((d.name,Image.fromarray(np.where(m[...,None],im,55))))
   sheet(imgs,len(groups)+1,200).save(R/(folder.name[:4]+'.jpg'))