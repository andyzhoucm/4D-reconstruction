"""Read-only checks on completed batches; write text metrics to stdout."""
import hashlib
import json
import sys
from pathlib import Path
import cv2

def read(p):
    return json.loads(p.read_text())

def summarize(root, name):
    key=name[:4]
    original=root/key
    p=root/'recovery'/key if (root/'recovery'/key).exists() else original
    d=p/'trial'
    assert (p/'progress').read_text().strip()=='complete', key
    source=read(original/'source.json')
    n=len(source['files'])
    checks=read(d/'verification.json')
    assert checks['ids_equal'] and checks['movie']==checks['compare']==n
    video=root/'videos'/(name+'.mp4')
    digest=hashlib.sha256(video.read_bytes()).hexdigest()
    assert digest==hashlib.sha256((d/'movie.mp4').read_bytes()).hexdigest()
    cap=cv2.VideoCapture(str(video))
    assert cap.get(5)==12 and (cap.get(3),cap.get(4))==(1280,960)
    count=0
    while cap.read()[0]:
        count+=1
    cap.release()
    assert count==n
    subject=read(d/'subject.json')
    rows=read(d/'metrics.json')
    bvh=sorted([x for part in d.glob('bvh*.json') for x in read(part)],key=lambda x:x['frame'])
    assert [x['frame'] for x in rows]==[x['frame'] for x in bvh]==list(range(n))
    screen=read(d/'screen.json')['summary']
    assert screen['frames']==n
    return dict(sequence=name,revision=source['revision'],frames=n,fps=12,
                status=(d/'STATUS').read_text().strip(),sha256=digest,groups=subject['groups'],
                no_visible_frames=sum(not r['retained'] for r in rows),
                missing_pixels=sum(r['missing'] for r in rows),
                inferred_pixels=sum(r.get('inferred',0) for r in rows),
                bvh_hits=sum(r['hits'] for r in bvh),screen=screen)

if __name__=='__main__':
    root=Path(sys.argv[1])
    print(json.dumps([summarize(root,k) for k in (root/'sequences.txt').read_text().split()],indent=2))
