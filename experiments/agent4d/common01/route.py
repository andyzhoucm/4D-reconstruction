from memorymovie import *
from PIL import Image
from acquire import sam,execute
def plan(d):
 data=read(d/'input.json');rows=data['rows'];mode=data['mode'];n=len(rows)
 ids=np.linspace(0,n-1,10).astype(int).tolist()
 if mode=='hybrid':
  boards=[];seeds=[]
  for i in range(n):
   m=np.isfinite(np.load(rows[i]['mask_depth']))
   if i in ids:
    im=np.array(rgb(rows[i]['rgb']));im[~m]=110
    boards.append((f'Mask {i}',Image.fromarray(im)))
  aux=sheet(boards,3,288)
  prompt='Compare RGB sheet and foreground proposals. Choose TRACK_CONSENSUS when reflections, background contamination, or holes on the moving object risk flicker; choose RAW only for accurate complete masks.'
  choices=['TRACK_CONSENSUS','RAW']
 elif mode=='rigid':
  auxs=[]
  for j,path in enumerate(data['assets']):
   z=np.load(path);v=z['v'];im,_=draw([(v,z['f'],z['c'])],(35,48),size=(228,208))
   auxs.append((f'ID {j}',Image.fromarray(im[:,:,::-1])))
  aux=sheet(auxs,2,308)
  prompt='Inspect measured meshes (second board) vs real objects. Choose ROBUST_ALBEDO only for single-color materials whose upper face or side is contaminated by shadow or foreign paint. Choose PRESERVE for patterned materials. Also give uniform list of integer IDs of ALL objects whose intrinsic material should be one color. Avoid removing prints.'
  choices=['ROBUST_ALBEDO','PRESERVE']
 else:
  a=np.array([mask(r['target_mask']).sum() for r in rows]);idx=np.argsort(np.abs(a-a.max()*.48))[:6]
  aux=sheet([(f'Area {a[i]/a.max():.2f}',rgb(rows[i]['rgb'])) for i in sorted(idx)],2,356)
  prompt='Partial visibility evidence on second board. Choose DEPTH_ORDER for a persistent rigid object covered/revealed progressively by an occluder. Choose FREE for real scene exit or uncertain identity.'
  choices=['DEPTH_ORDER','FREE']
 ans=Policy(d,3).ask('route',prompt+' JSON dictionary keys tool, uniform (list, empty when not needed), reason.',[sheet([(i,rgb(rows[i]['rgb'])) for i in ids],3,293),aux],lambda a:a['tool'] in choices and isinstance(a.get('uniform',[]),list))
 write(d/'route.json',ans);print(d.name,ans,flush=True)
 if ans['tool']=='TRACK_CONSENSUS':
  refs=[];areas=np.array([np.isfinite(np.load(r['mask_depth'])).sum() for r in rows])
  for seg in np.array_split(np.arange(n),max(1,round(n/12))):
   i=int(seg[np.argmin(abs(areas[seg]-np.percentile(areas[seg],66)))])
   m=np.isfinite(np.load(rows[i]['mask_depth'])).astype('uint8')
   m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((5,5),'uint8'))
   cv2.imwrite(str(d/f'anchor{i}.png'),m*255);refs.append(i)
  write(d/'seed.json',dict(sam,frames=rows,seed=refs[0],refs=refs,out=str(d)))
  execute('multi.py',d/'seed.json',d)
if __name__=='__main__':
 for name in sys.argv[1:]:plan(R/name)