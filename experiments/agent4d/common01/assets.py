"""Tool adapters; object IDs and camera intrinsics are supplied by the manifest."""
from pathlib import Path
import numpy as np
from PIL import Image
from agent.data import read,write,rgb,mask
from agent.geometry import transfer
from agent.tools import Live
from policy import sheet
def canonical(gs,width,height,focal):
    z=float(np.median(gs[:,2]))
    if z<=0:raise ValueError('camera convention')
    s=1.5*(2*np.tan(np.deg2rad(49.1/2))*focal/max(width,height))/z
    return transfer(gs,(np.diag([1.,-1.,-1.]),s,np.array([0.,0.,s*z])))
def read_cache(record,frame):
    path=Path(record['folder']);r=read(path/'optimization_report.json')
    if r['accepted'] is not True or r.get('smoke') or r.get('unchecked_interiors') or any(r['triangle_overlap_pairs'].values()):raise ValueError('unaccepted scene')
    tr=read(path/'poses.json');parts=[]
    if set(tr)!=set(frame['masks']) or set(tr)!=set(record['assets']):raise ValueError('wrong tracks')
    with np.load(path/'optimized_meshes.npz') as scene:
        for n,x in tr.items():
            if Path(r['manifest']['image']['target_masks'][n]).resolve()!=Path(frame['masks'][n]).resolve():raise ValueError('mask mismatch')
            T=np.array(x['rotation_column']),x['uniform_scale'],np.array(x['translation'])
            with np.load(record['assets'][n]) as asset:
                assert np.array_equal(asset['f'],scene[n+'_faces'])
                assert np.allclose(T[1]*asset['v']@T[0].T+T[2],scene[n+'_vertices'],atol=1e-5)
                parts.append(transfer(asset['g'],T))
    return np.vstack(parts)
def fresh(plan,frame,root,tools,config,policy,imsize,focal):
    groups=plan['groups'];names=['part'+str(j) for j in range(len(groups))]
    target=dict(id=frame['id'],rgb=frame['rgb'],masks={})
    for name,group in zip(names,groups):
        union=np.logical_or.reduce([mask(frame['masks'][k]) for k in group if k in frame['masks']])
        if not union.any():raise ValueError('invisible group')
        p=root/(name+'.png');Image.fromarray(union.astype(np.uint8)*255).save(p);target['masks'][name]=str(p)
    tools.focal=focal
    chosen={}
    for name in names:
        folder=root/name;folder.mkdir()
        items=tools.sam(folder,target,name,[(target,s) for s in config['seeds']])
        write(folder/'pool.json',items)
        labels=[chr(65+i) for i in range(len(items))]
        pages=[]
        for idx in range(0,len(items),3):
            page=Image.new('RGB',(740,225*len(items[idx:idx+3])),'#112536')
            from PIL import ImageDraw,ImageFont
            for k,item in enumerate(items[idx:idx+3]):
                ImageDraw.Draw(page).text((12,225*k+3),'ID   '+labels[idx+k],fill='white',font=ImageFont.truetype('DejaVuSans.ttf',23))
                page.paste(rgb(item['views']).resize((740,185)),(0,225*k+36))
            pages.append(page)
        a=policy.ask('rank_'+name,'First picture is RGB target, following rows labelled by ID show one 3D candidate per row from multiple viewpoints. Choose one complete plausible asset, avoid fused or distorted geometry. Allowed ID letters '+str(labels)+'. Exact JSON object with keys choice (a single allowed letter) and reason. Do not use numbers.',[rgb(frame['rgb'])]+pages,lambda a:a['choice'] in labels)
        chosen[name]=items[labels.index(a['choice'])]
    write(root/'chosen.json',chosen)
    if len(names)==1:
        with np.load(chosen[names[0]]['path']) as x:return x['g']
    # Only a validated composition can be used for multi-object propagation.
    m=read(config['template']);m['objects']=[dict(name=n) for n in names]
    m['image']=dict(size=list(imsize),focal=focal,target_masks=target['masks'])
    m['fixed_objects']=[names[plan['fixed']]]
    m['contacts']=[dict(a=names[a],b=names[b],target=0,tolerance=.01,samples=8192,fraction=.005) for a,b in plan['contacts']]
    m['max_penetration_over_D']=.001
    file=root/'scene.json';write(file,m);live=Live(dict(config,template=str(file),objects=names))
    for attempt in range(2):
        out=root/('align'+str(attempt));out.mkdir()
        r=live.align(out,target,chosen,attempt);write(out/'feedback.json',r)
        if r['accepted']:return np.load(out/'camera_gaussians.npy')
        if attempt==0:
            a=policy.ask('recovery','Blender rejected composition. '+str(r)+' Choose action REALIGN for a more conservative pose attempt, or STOP. Keys action, reason.',[rgb(frame['rgb'])],lambda a:a['action'] in ['REALIGN','STOP'])
            if a['action']=='STOP':break
    raise RuntimeError('no validated scene')
