from memorymovie import *
from PIL import Image
import traceback
sam=read(W/'case2.json')['sam2']
def execute(program,arg,out):
 with open(out/'worker.log','a') as f:subprocess.run(sam['command']+[str(R/program),str(arg)],stdout=f,stderr=f,check=True)
def prepare(folder,out):
 out.mkdir(exist_ok=True,parents=True)
 files=sorted(folder.glob('*.png'))
 rows=[dict(id=int(p.stem),rgb=str(p),masks={}) for p in files]
 pol=Policy(out,6)
 ix=np.linspace(0,len(rows)-1,min(9,len(rows))).astype(int).tolist()
 board=sheet([(f'frame {i}',rgb(files[i])) for i in ix],3,310)
 sel=pol.ask('focus','Identify manipulated object(s) from RGB alone. Do not target hand, gripper, tools, people, table, container reflections or background. Include counterpart when being covered or interacted with. Choose a clear frame from '+str(ix)+'. Decide whether single rigid body RIGID or opening, multiple, deforming, fluid or topology changes SURFACE. Return dictionary with keys frame (integer), target (short English), motion (RIGID or SURFACE), reason.',[board],lambda a:a['frame'] in ix and a['motion'] in ['SURFACE','RIGID'] and a['target'])
 write(out/'focus.json',sel)
 idx=sel['frame'];im=rgb(files[idx]);write(out/'amg.json',dict(sam,rgb=str(files[idx])))
 execute('amg.py',out,out)
 cand={};cards=[]
 for p in sorted(out.glob('m[0-9]*.png')):
  m=mask(p);y,x=np.where(m);key=len(cand)+1;cand[key]=p
  img=np.array(im);img[~m]=175
  cards.append((f'ID {key}  area {100*m.mean():.1f}%',Image.fromarray(img).crop((x.min(),y.min(),x.max()+1,y.max()+1))))
 def valid(a):
  ids=a['ids']
  return 0<len(ids)<=5 and all(k in cand for k in ids) and all((mask(cand[k])&mask(cand[l])).sum()<.35*min(mask(cand[k]).sum(),mask(cand[l]).sum()) for j,k in enumerate(ids) for l in ids[:j])
 ans=pol.ask('choose','Target: '+sel['target']+'. Select SAM candidate IDs on the sheets for target only; whole objects preferred. Do not select hands, table, shadows, tools or background. Return JSON dictionary keys ids (list of integer IDs, disjoint, at most five), reason.',[im]+[sheet(cards[j:j+12],4,211) for j in range(0,len(cards),12)],valid)
 write(out/'chosen.json',ans)
 paths=[str(cand[k]) for k in ans['ids']]
 write(out/'seed.json',dict(sam,boxes=paths,seed=idx,frames=rows,out=str(out)))
 execute('tracker.py',out/'seed.json',out)
 for j,r in enumerate(rows):r['masks']={str(k):str(out/f'{j}_{k+1}.png') for k in range(len(paths))}
 write(out/'tracks.json',rows)
 subprocess.run(['/usr/local/miniconda3/envs/sam3d-objects/bin/python',str(R/'metric.py'),str(out)],check=True)
 print('DONE',folder.name,sel,ans,flush=True)
if __name__=='__main__':
 for name in sys.argv[1:]:
  folder=Path(name).resolve()
  try:prepare(folder,R/folder.name)
  except Exception:traceback.print_exc()