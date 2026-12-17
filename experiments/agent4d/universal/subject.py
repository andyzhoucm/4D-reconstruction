"""One cached multimodal role decision per sequence. No filenames or labels sent."""
import json,sys,cv2,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw,ImageOps
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'common01'))
from policy import Policy

def roles(a,n):
    if not isinstance(a,dict) or type(a.get('fruit_cut')) is not bool:return None
    if not a.get('action') or not a.get('subject'):return None
    labels=a.get('roles')
    if not isinstance(labels,dict) or set(labels)!={str(i) for i in range(n)}:return None
    if any(x not in ('target','part','operator','tool','blade','background','unknown') for x in labels.values()):return None
    return [labels[str(i)] in ('target','part') or (a['fruit_cut'] and labels[str(i)]=='blade') for i in range(n)]

def evidence(rows):
    n=len(rows[0]['masks']);samples=np.unique(np.linspace(0,len(rows)-1,min(len(rows),36)).astype(int))
    raw={i:cv2.imread(rows[i]['rgb']) for i in samples}
    context=Image.new('RGB',(768,576))
    for k,i in enumerate(samples[np.linspace(0,len(samples)-1,9).astype(int)]):
        context.paste(Image.fromarray(raw[i][:,:,::-1]).resize((256,192)),(k%3*256,k//3*192))
    images=[context]
    for j in range(n):
        if j%4==0:
            board=Image.new('RGB',(768,192*min(n-j,4)),(34,40,49));images.append(board)
        y=j%4*192
        ImageDraw.Draw(board).text((2,y+4),'ID '+str(j),fill='white')
        for col,group in enumerate(np.array_split(samples,3)):
            def read(i):return cv2.imread(rows[i]['masks'][str(j)],0)>127
            m,i=max(((read(i),i) for i in group),key=lambda pair:pair[0].sum())
            if not m.any():continue
            im=raw[i][:,:,::-1].copy();im[~m]=im[~m]*.16
            contour=cv2.findContours(m.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
            cv2.drawContours(im,contour,-1,(0,255,200),1)
            a,b,w,h=cv2.boundingRect(m.astype('uint8'));r=max(8,max(w,h)//5)
            crop=Image.fromarray(im[max(0,b-r):b+h+r,max(0,a-r):a+w+r])
            board.paste(ImageOps.pad(crop,(238,188)),(48+col*240,y+2))
    return images

def run(d):
    rows=json.loads((d/'tracks.json').read_text());n=len(rows[0]['masks'])
    cache=d/'subject.json'
    if cache.exists():answer=json.loads(cache.read_text())
    else:
        if (d/'subject_0.jpg').exists():raise RuntimeError('previous semantic request already attempted')
        prompt="""First infer the central physical object(s) and action across the nine chronological frames in image one. Then classify each numbered row in later images. Each row shows the same candidate at up to three times; ONLY the bright region inside the cyan boundary counts, never the dim context. Keep the object being acted on, moved, opened, transformed or revealed and its real parts, including static parts. Reject unrelated regions even if they move or touch it. Humans, hands, arms, gloves, clothing are operator. Walls, floor, furniture, screens, supports, shadows and floating clutter are background unless the actual item being demonstrated. Manipulators, rods, strings, grippers and operating tools are tool. Only if fruit is actually being cut mark the cutting knife blade (including its handle) as blade and set fruit_cut true. Never include a hand holding it. Mixed unrelated masks and unrecognizable scraps are unknown. Use target for the main object, part for integral pieces. Return action and subject as short strings, fruit_cut as boolean, roles as a JSON object mapping EVERY decimal ID string to exactly one of target,part,operator,tool,blade,background,unknown, plus reason. IDs: """+str(list(range(n)))
        if (d/"intent.txt").is_file():
            prompt+=" The human supplied this scene description. Prioritize its named moving subject even if small or intermittently hidden. A backdrop is context, not the subject. Use the visual rows to map the named subject to target. Description: "+(d/"intent.txt").read_text()[:500]
        answer=Policy(d,1).ask('subject',prompt,evidence(rows),lambda a:roles(a,n) is not None)
        cache.write_text(json.dumps(answer,ensure_ascii=False))
    keep=roles(answer,n)
    if not keep or 'target' not in answer['roles'].values():raise ValueError('no semantic target')
    (d/'activity.json').write_text(json.dumps(dict(keep=keep,source='subject.json',qwen_called=True)))
if __name__=='__main__':run(Path(sys.argv[1]))
