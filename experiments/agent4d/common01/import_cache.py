"""One-time import of existing scene caches. No per-frame corrections."""
from memorymovie import *
from PIL import Image
import importlib.util
D=W/'memory01';O=W/'pose01'
def outdir(name):
 d=R/name;d.mkdir(exist_ok=True);return d
def savepack(d,rows,assets,**extra):
 write(d/'input.json',dict(rows=rows,assets=assets,**extra))
def mesh(d,j,v,f,c):
 p=d/f'mesh{j}.npz';np.savez(p,v=v.astype('f'),f=f.astype('i'),c=c.astype('f'));return str(p)
def load_old():
 spec=importlib.util.spec_from_file_location('cached',O/'perspective.py')
 a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a);a.R=O
 a.S=np.array(read(O/'cupboxes.json'));a.plan=read(O/'tools.json');a.write=lambda *args:None;a.prep()
 d=outdir('cups');assets=[mesh(d,j,*p) for j,p in enumerate(a.parts)]
 link=read(D/'recall/hypotheses.json');k=int(link['decision']['policy']=='FOLLOW_B')
 for i,r in enumerate(a.rs):
  r.update(target_mask=str(D/'recall'/str(int(i>a.n//2))/f'{min(i,a.n-1-i)}_1.png'),positions=a.xyz[i].tolist(),rotations=a.rot[i].tolist())
 savepack(d,a.rs,assets,relation=dict(cover=k,target=len(assets)-1),focal=float(F),size=[640,360],mode='perspective')
 d=outdir('blocks');rows=read(L/'delta/tracks.json');s=read(O/'solved.json')
 names=read(L/'bricks/meta.json')['names']+['additional'];assets=[]
 for j,name in enumerate(names):
  z=np.load(O/f'solid{j}.npz');c=np.load(L/'blockmovie/extra.npz' if name=='additional' else L/f'bricks/{name}.npz')['c']
  assets.append(mesh(d,j,z['v'],z['f'],c))
 for r,e in zip(rows,s['frames']):r.update(positions=e['xyz'],inferred=e['inferred'])
 savepack(d,rows,assets,mode='rigid')
 d=outdir('shuffle');rows=[];src=L/'mate';meta=read(src/'meta.json');k=meta['k'];n=meta['names'][0]
 p=read(src/f'{k}.json')[n];z=np.load(src/(n+'.npz'));v=z['v']@np.array(p['rotation_column']).T+np.array(p['translation'])
 v=(v-v.mean(0))*F/np.median(v[:,2]);v[:,0]-=v[:,2]*(210-320)/F
 for i,(f,r) in enumerate(zip(sorted(next((D/'full').glob('*')).glob('*.png')),read(D/'stable/shuffle.json')['frames'])):
  rows.append(dict(id=i,rgb=str(f),mask_depth=str(D/'stable/maps'/f'{i}.npy'),exclude=str(D/'track'/f'{i}_1.png'),pose=r['pose']))
 savepack(d,rows,[mesh(d,0,v,z['f'],z['c'])],mode='hybrid')
if __name__=='__main__':load_old()