from policy import Policy,Image,sheet
from pathlib import Path
import numpy as np,json
for k in ['0078']:
 d=Path(k);n=len(json.load(open(d/'source.json'))['files'])
 imgs=[(str(i),Image.open(d/f'rgb/{i:06}.png')) for i in np.linspace(0,n-1,12,dtype=int)]
 q={'0080':'Inspect the knife and banana. Identify split and stationary intervals.','0078':'Identify turning, stationary, closing and opening phases of pencil box.','0103':'Inspect bellows only. Identify compression, release and rotation with nozzle.'}[k]
 try:
  a=Policy(d,3).ask('review_long',q+' Use source frame indices. For this pencil case set model to HINGED. Return a single JSON dictionary with fields phases (list of strings), reason (brief evidence), model (one of SEPARATE_RIGID, HINGED, BELLOWS). Do not return coordinates.',[sheet(imgs,3,370)],lambda a:a['model'] in ['SEPARATE_RIGID','HINGED','BELLOWS'] and isinstance(a['phases'],list))
  (d/'review.json').write_text(json.dumps(a,ensure_ascii=False))
 except Exception as e:print(type(e).__name__)
